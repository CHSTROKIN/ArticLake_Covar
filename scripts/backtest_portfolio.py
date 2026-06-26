"""Backtest script for Markowitz Minimum Variance Portfolio evaluation."""

import argparse
import logging
import pickle
import random
import time
from typing import Optional
import numpy as np
import pandas as pd
import torch
import os
from pathlib import Path
from utils import (
    set_seed,
    compute_portfolio_variance,
    compute_portfolio_return,
    get_min_variance_weights,
    get_equal_weights,
    plot_error_metrics,
    plot_returns_and_variance,
    plot_portfolio_weights,
    plot_extra_analytics,
    diagnose_prediction_dynamics,
    generate_paired_heatmaps,
    generate_gif_from_images,
    generate_price_line_charts,
    analyze_matrix_activity,
    plot_variance_diagnostics,
)
from tqdm import tqdm

from artic_lake.visualization.plotter import CorrelationPlotter
from artic_lake.data.cache_manager import CacheManager

from artic_lake.data import (
    ArrowDataFetcher,
    DataProcessor,
    HayashiYoshidaEstimator,
    create_time_split_dataloaders,
    resolve_asset_map,
    OUTRIGHT_ASSETS,
    MIXED_ASSETS,
)
from artic_lake.models import (
    SimpleNN,
    TimeSeriesTransformer,
    GraphTransformer,
    GraphFactorTransformer,
    EWMABaseline,
    DCCGARCHBaseline,
    NeuralCovPredictor,
    HARDRDBaseline,
    GraphTransformerAbalation,
    GraphTransformerAbalationAverage,
    GraphAblationTransformerAxial,
    GraphTransformerDual,
    GraphTransformerJoint,
    GraphTransformerJointAblationAverage,
    GraphTransformerJointAblationNoAxial,
    EigenShrinkageNet,
    apply_eigen_shrinkage,
)
from artic_lake.models.vhar import VHARBaseline, VHARQBaseline
from artic_lake.models.harq_drd import HARQDRDBaseline
from artic_lake.models.semi_har import SemiHARBaseline, SemiVHARBaseline
from artic_lake.models.mheavy import MHEAVYBaseline
from artic_lake.models.chol_mf import CholMFBaseline, HARDRDMFBaseline
from artic_lake.models.average import AverageOracleBaseline, HistoricalAverageBaseline, HistoricalBasicBaseline, PreviousDayHYBaseline, IdentityBaseline
from artic_lake.models.naive_baseline import MLEBaseline, LSBaseline, QISBaseline
from artic_lake.models.hy_baselines import (
    HARDRDHYBaseline,
    VHARHYBaseline,
    DCCGARCHHYBaseline,
    EWMAHYBaseline,
    MLEHYBaseline,
    LSHYBaseline,
    QISHYBaseline,
)
from artic_lake.models.variance_predictor import VariancePredictor
from artic_lake.data.constants import FEATURE_RETURN_SCALE, RETURN_BPS_SCALE, build_anchor_map
from artic_lake.config.constants import (
    DEFAULT_ARROW_PATH,
    BACKTEST_ARROW_PATH,
    BACKTEST_TEST_ARROW_PATH,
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
    DEFAULT_TARGET_HORIZON,
    DEFAULT_USE_GRAPH_TRANSFORMER,
    DEFAULT_USE_GRAPH_TRANSFORMER_ABALATION,
    DEFAULT_USE_GRAPH_FACTOR_TRANSFORMER,
    DEFAULT_USE_TRANSFORMER,
    DEFAULT_USE_SIMPLE_NN,
    DEFAULT_USE_NEURAL_COV,
    DEFAULT_USE_EWMA,
    DEFAULT_USE_DCC_GARCH,
    DEFAULT_USE_HAR_DRD,
    DEFAULT_USE_VHAR,
    DEFAULT_USE_MLE,
    DEFAULT_USE_LS,
    DEFAULT_USE_QIS,
    DEFAULT_USE_HIST_AVG_HY,
    DEFAULT_USE_HIST_AVG_BASIC,
    DEFAULT_USE_ORACLE_AVG,
    DEFAULT_USE_PREV_DAY_HY,
    DEFAULT_USE_IDENTITY,
    DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER,
    DEFAULT_CHECKPOINT_GRAPH_FACTOR_TRANSFORMER,
    DEFAULT_CHECKPOINT_TRANSFORMER,
    DEFAULT_CHECKPOINT_SIMPLE_NN,
    DEFAULT_CHECKPOINT_NEURAL_COV,
    DEFAULT_HAR_SHORT_WIN,
    DEFAULT_HAR_MED_WIN,
    DEFAULT_HAR_LONG_WIN,
    DEFAULT_VHAR_SHORT_WIN,
    DEFAULT_VHAR_MED_WIN,
    DEFAULT_VHAR_LONG_WIN,
    DEFAULT_EWMA_ALPHA,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_ARROW_PATH_2,
    DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_ABLATION,
    DEFAULT_USE_GRAPH_TRANSFORMER_ABALATION_AVERAGE,
    DEFAULT_USE_GRAPH_TRANSFORMER_ABALATION_AXIAL,
    DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_ABLATION_AVERAGE,
    DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_ABLATION_AXIAL,
    DEFAULT_USE_HAR_DRD_HY,
    DEFAULT_USE_VHAR_HY,
    DEFAULT_USE_DCC_GARCH_HY,
    DEFAULT_USE_EWMA_HY,
    DEFAULT_USE_MLE_HY,
    DEFAULT_USE_LS_HY,
    DEFAULT_USE_QIS_HY,
    DEFAULT_USE_VARIANCE_PREDICTOR,
    DEFAULT_CHECKPOINT_VARIANCE_PREDICTOR,
    DEFAULT_USE_EIGEN_SHRINKAGE,
    DEFAULT_CHECKPOINT_EIGEN_SHRINKAGE,
    DEFAULT_USE_GRAPH_TRANSFORMER_JOINT,
    DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_JOINT,
    DEFAULT_USE_GRAPH_TRANSFORMER_JOINT_ABLATION_AVERAGE,
    DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_JOINT_ABLATION_AVERAGE,
    DEFAULT_USE_GRAPH_TRANSFORMER_JOINT_NO_AXIAL,
    DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_JOINT_NO_AXIAL,
    DEFAULT_USE_JOINT_VARIANCE_PREDICTOR,
    DEFAULT_CHECKPOINT_JOINT_VARIANCE_PREDICTOR,
    DEFAULT_SAE_CHECKPOINT_DIR,
    DEFAULT_HEATMAP_MODEL,
    DEFAULT_VOL_MODE,
    DEFAULT_USE_GRAPH_TRANSFORMER_DUAL,
    DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_DUAL,
    DEFAULT_WEIGHT_MODE,
    DEFAULT_MAX_LEVERAGE,
    DEFAULT_USE_VHARQ,
    DEFAULT_USE_HARQ_DRD,
    DEFAULT_USE_SEMI_HAR,
    DEFAULT_USE_SEMI_VHAR,
    DEFAULT_USE_MHEAVY,
    DEFAULT_USE_CHOL_MF,
    DEFAULT_USE_HAR_DRD_MF,
    DEFAULT_CACHE_DIR,
    NICKEL_CRISIS_START,
    NICKEL_CRISIS_END,
)
from artic_lake.data.reconstruction import build_reconstruction_matrix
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

plotter = CorrelationPlotter()


def _validate_checkpoint_params(
    checkpoint_path: str,
    checkpoint: dict,
    args,
    model_label: str,
    n_assets: int,
):
    """Raise ValueError if checkpoint model_params are inconsistent with CLI args.

    Only validates keys that were saved in model_params (old checkpoints without
    the key are silently skipped with a warning).
    """
    if "model_params" not in checkpoint:
        logger.warning(
            f"[{model_label}] Checkpoint '{checkpoint_path}' has no model_params metadata — "
            "cannot validate consistency with CLI args. Re-train to embed metadata."
        )
        return

    saved = checkpoint["model_params"]

    # Map of checkpoint key -> (CLI/runtime value, human-readable flag or description)
    checks = {
        "window_size": (args.window_size, "--window_size"),
        "stride":      (args.stride,      "--stride"),
        "batch_size":  (args.batch_size,  "--batch_size"),
        "n_assets":    (n_assets,         "--assets (resolved asset count)"),
        "bar_size":    (args.bar_size,    "--bar_size"),
        "target_size": (args.target_size, "--target_size"),
    }

    mismatches = []
    for key, (cli_val, flag) in checks.items():
        if key not in saved:
            continue
        if saved[key] != cli_val and key != 'batch_size':
            mismatches.append(
                f"  {flag}: checkpoint={saved[key]!r}, CLI={cli_val!r}"
            )

    if mismatches:
        lines = "\n".join(mismatches)
        raise ValueError(
            f"[{model_label}] Checkpoint '{checkpoint_path}' is inconsistent with "
            f"the current CLI arguments:\n{lines}\n"
            "Either point to the correct checkpoint or adjust the CLI flags to match."
        )


def build_active_models(args, n_assets, n_metals, n_tenors, window_size, device):
    """Build active models based on --use_* flags.

    Returns:
        dict: {model_name: model_instance} for all active models
    """
    models = {}

    # =========================================================================
    # Neural Models
    # =========================================================================
    if args.use_graph_transformer:
        checkpoint_path = args.checkpoint_graph_transformer
        if checkpoint_path and Path(checkpoint_path).exists():
            logger.info(f"Loading GraphTransformer from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            _validate_checkpoint_params(checkpoint_path, checkpoint, args, "GraphTransformer", n_assets)
            state_dict = (
                checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
            )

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
            models["GraphTransformer"] = model
            logger.info("GraphTransformer loaded successfully.")
        else:
            logger.warning(f"GraphTransformer checkpoint not found at {checkpoint_path}, skipping.")

    if args.use_graph_factor_transformer:
        checkpoint_path = args.checkpoint_graph_factor_transformer
        if checkpoint_path and Path(checkpoint_path).exists():
            logger.info(f"Loading GraphFactorTransformer from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            _validate_checkpoint_params(checkpoint_path, checkpoint, args, "GraphFactorTransformer", n_assets)
            state_dict = (
                checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
            )

            n_features = 4
            if "time_encoder.weight_ih_l0" in state_dict:
                n_features = state_dict["time_encoder.weight_ih_l0"].shape[1]

            model = GraphFactorTransformer(
                n_metals=n_metals,
                n_tenors=n_tenors,
                window_size=window_size,
                d_model=64,
                n_head=4,
                rank=4,
                n_features=n_features,
                device=device,
            )
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()
            models["GraphFactorTransformer"] = model
            logger.info("GraphFactorTransformer loaded successfully.")
        else:
            logger.warning(f"GraphFactorTransformer checkpoint not found at {checkpoint_path}, skipping.")
    
    if args.use_graph_transformer_ablation:
        checkpoint_path = args.checkpoint_graph_transformer_ablation
        if checkpoint_path and Path(checkpoint_path).exists():
            logger.info(f"Loading GraphTransformer Abaltion from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            _validate_checkpoint_params(checkpoint_path, checkpoint, args, "GraphTransformerAbalation", n_assets)
            state_dict = (
                checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
            )

            n_features = 4
            if "time_encoder.weight_ih_l0" in state_dict:
                n_features = state_dict["time_encoder.weight_ih_l0"].shape[1]

            model = GraphTransformerAbalation(
                n_metals=n_metals,
                n_tenors=n_tenors,
                window_size=window_size,
                d_model=64,
                n_head=4,
                rank=4,
                n_features=n_features,
                device=device,
            )
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()
            models["GraphTransformerAbalation"] = model
            logger.info("GraphTransformerAbalation loaded successfully.")
        else:
            logger.warning(f"GraphTransformerAbalation checkpoint not found at {checkpoint_path}, skipping.")

    if args.use_graph_transformer_ablation_average:
        checkpoint_path = args.checkpoint_graph_transformer_ablation_average
        if checkpoint_path and Path(checkpoint_path).exists():
            logger.info(f"Loading GraphTransformerAbalationAverage from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            _validate_checkpoint_params(checkpoint_path, checkpoint, args, "GraphTransformerAbalationAverage", n_assets)
            state_dict = (
                checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
            )

            n_features = 4
            if "time_encoder.weight_ih_l0" in state_dict:
                n_features = state_dict["time_encoder.weight_ih_l0"].shape[1]

            model = GraphTransformerAbalationAverage(
                n_metals=n_metals,
                n_tenors=n_tenors,
                window_size=window_size,
                d_model=64,
                n_head=4,
                rank=4,
                n_features=n_features,
                device=device,
            )
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()
            models["GraphTransformerAbalationAverage"] = model
            logger.info("GraphTransformerAbalationAverage loaded successfully.")
        else:
            logger.warning(f"GraphTransformerAbalationAverage checkpoint not found at {checkpoint_path}, skipping.")

    if args.use_graph_transformer_ablation_axial:
        checkpoint_path = args.checkpoint_graph_transformer_ablation_axial
        if checkpoint_path and Path(checkpoint_path).exists():
            logger.info(f"Loading GraphAblationTransformerAxial from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            _validate_checkpoint_params(checkpoint_path, checkpoint, args, "GraphAblationTransformerAxial", n_assets)
            state_dict = (
                checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
            )

            n_features = 8
            if "time_encoder.weight_ih_l0" in state_dict:
                n_features = state_dict["time_encoder.weight_ih_l0"].shape[1]

            model = GraphAblationTransformerAxial(
                n_metals=n_metals,
                n_tenors=n_tenors,
                window_size=window_size,
                d_model=64,
                n_head=4,
                rank=10,
                n_features=n_features,
                device=device,
            )
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()
            models["GraphAblationTransformerAxial"] = model
            logger.info("GraphAblationTransformerAxial loaded successfully.")
        else:
            logger.warning(f"GraphAblationTransformerAxial checkpoint not found at {checkpoint_path}, skipping.")

    if args.use_graph_transformer_dual:
        checkpoint_path = args.checkpoint_graph_transformer_dual
        if checkpoint_path and Path(checkpoint_path).exists():
            logger.info(f"Loading GraphTransformerDual from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            _validate_checkpoint_params(checkpoint_path, checkpoint, args, "GraphTransformerDual", n_assets)
            state_dict = (
                checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
            )

            n_features = 4
            if "time_encoder.weight_ih_l0" in state_dict:
                n_features = state_dict["time_encoder.weight_ih_l0"].shape[1]

            model = GraphTransformerDual(
                n_metals=n_metals,
                n_tenors=n_tenors,
                window_size=window_size,
                d_model=64,
                n_head=4,
                rank=4,
                n_features=n_features,
                device=device,
            )
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()
            models["GraphTransformerDual"] = model
            logger.info("GraphTransformerDual loaded successfully.")
        else:
            logger.warning(f"GraphTransformerDual checkpoint not found at {checkpoint_path}, skipping.")

    if args.use_graph_transformer_joint:
        checkpoint_path = args.checkpoint_graph_transformer_joint
        if checkpoint_path and Path(checkpoint_path).exists():
            logger.info(f"Loading GraphTransformerJoint from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            _validate_checkpoint_params(checkpoint_path, checkpoint, args, "GraphTransformerJoint", n_assets)
            state_dict = (
                checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
            )

            n_features = 4
            if "time_encoder.weight_ih_l0" in state_dict:
                n_features = state_dict["time_encoder.weight_ih_l0"].shape[1]
            # if "time_encoder.weight_ih_l0" in state_dict:
            #     total_input_size = state_dict["time_encoder.weight_ih_l0"].shape[1]
            #     # 你的 patch_size 是 24，用总维度除以它还原出原始的 n_features (42)
            #     # 如果你的其他模型也用了 patch_size，可以写一个通用的除法
            #     patch_size = getattr(args, 'patch_size', 24) 
            #     n_features = total_input_size // patch_size

            model = GraphTransformerJoint(
                n_metals=n_metals,
                n_tenors=n_tenors,
                window_size=window_size,
                d_model=64,
                n_head=4,
                l_max=60,
                n_features=n_features,
                device=device,
            )
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()
            models["PairwiseAxialTransformers"] = model
            logger.info("PairwiseAxialTransformers loaded successfully.")
        else:
            logger.warning(f"GraphTransformerJoint checkpoint not found at {checkpoint_path}, skipping.")

    if args.use_graph_transformer_joint_ablation_average:
        checkpoint_path = args.checkpoint_graph_transformer_joint_ablation_average
        if checkpoint_path and Path(checkpoint_path).exists():
            logger.info(f"Loading GraphTransformerJointAblationAverage from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            _validate_checkpoint_params(checkpoint_path, checkpoint, args, "GraphTransformerJointAblationAverage", n_assets)
            state_dict = (
                checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
            )

            n_features = 4
            if "time_encoder.weight_ih_l0" in state_dict:
                n_features = state_dict["time_encoder.weight_ih_l0"].shape[1]

            model = GraphTransformerJointAblationAverage(
                n_metals=n_metals,
                n_tenors=n_tenors,
                window_size=window_size,
                d_model=64,
                n_head=4,
                l_max=60,
                n_features=n_features,
                device=device,
            )
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()
            models["PAT-AblationAverage"] = model
            logger.info("PAT-AblationAverage loaded successfully.")
        else:
            logger.warning(f"GraphTransformerJointAblationAverage checkpoint not found at {checkpoint_path}, skipping.")

    if args.use_graph_transformer_joint_no_axial:
        checkpoint_path = args.checkpoint_graph_transformer_joint_no_axial
        if checkpoint_path and Path(checkpoint_path).exists():
            logger.info(f"Loading GraphTransformerJointAblationNoAxial from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            _validate_checkpoint_params(checkpoint_path, checkpoint, args, "GraphTransformerJointNoAxial", n_assets)
            state_dict = (
                checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
            )

            n_features = 4
            if "time_encoder.weight_ih_l0" in state_dict:
                n_features = state_dict["time_encoder.weight_ih_l0"].shape[1]

            model = GraphTransformerJointAblationNoAxial(
                n_metals=n_metals,
                n_tenors=n_tenors,
                window_size=window_size,
                d_model=64,
                n_head=4,
                l_max=60,
                n_features=n_features,
                device=device,
            )
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()
            models["PAT-NoAxial"] = model
            logger.info("PAT-NoAxial loaded successfully.")
        else:
            logger.warning(f"GraphTransformerJointNoAxial checkpoint not found at {checkpoint_path}, skipping.")

    if args.use_transformer:
        checkpoint_path = args.checkpoint_transformer
        if checkpoint_path and Path(checkpoint_path).exists():
            logger.info(f"Loading Transformer from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            _validate_checkpoint_params(checkpoint_path, checkpoint, args, "Transformer", n_assets)
            state_dict = (
                checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
            )

            model = TimeSeriesTransformer(
                n_assets=n_assets,
                window_size=window_size,
                d_model=32,
                n_head=4,
                device=device,
            )
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()
            models["Transformer"] = model
            logger.info("Transformer loaded successfully.")
        else:
            logger.warning(f"Transformer checkpoint not found at {checkpoint_path}, skipping.")

    if args.use_simple_nn:
        checkpoint_path = args.checkpoint_simple_nn
        if checkpoint_path and Path(checkpoint_path).exists():
            logger.info(f"Loading SimpleNN from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            _validate_checkpoint_params(checkpoint_path, checkpoint, args, "SimpleNN", n_assets)
            state_dict = (
                checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
            )

            model = SimpleNN(
                n_assets=n_assets,
                window_size=window_size,
                hidden_dim=128,
                encoder_dim=64,
                device=device,
            )
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()
            models["SimpleNN"] = model
            logger.info("SimpleNN loaded successfully.")
        else:
            logger.warning(f"SimpleNN checkpoint not found at {checkpoint_path}, skipping.")

    if args.use_neural_cov:
        checkpoint_path = args.checkpoint_neural_cov
        if checkpoint_path and Path(checkpoint_path).exists():
            logger.info(f"Loading NeuralCovPredictor from {checkpoint_path}...")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            _validate_checkpoint_params(checkpoint_path, checkpoint, args, "NeuralCov", n_assets)
            state_dict = (
                checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
            )

            model = NeuralCovPredictor(
                n_assets=n_assets,
                window_size=window_size,
                device=device,
            )
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()
            models["NeuralCov"] = model
            logger.info("NeuralCovPredictor loaded successfully.")
        else:
            logger.warning(f"NeuralCov checkpoint not found at {checkpoint_path}, skipping.")

    # =========================================================================
    # Classical Baselines
    # =========================================================================
    if args.use_ewma:
        models["EWMA"] = EWMABaseline()
        logger.info("EWMA baseline activated.")

    if args.use_dcc_garch:
        models["DCC-GARCH"] = DCCGARCHBaseline()
        logger.info("DCC-GARCH baseline activated.")

    if args.use_har_drd:
        models["HAR-DRD"] = HARDRDBaseline(
            short_win=args.har_short_win,
            med_win=args.har_med_win,
            long_win=args.har_long_win,
        )
        logger.info(f"HAR-DRD baseline activated (short={args.har_short_win}, med={args.har_med_win}, long={args.har_long_win}).")

    if args.use_vhar:
        models["VHAR"] = VHARBaseline(
            short_win=args.vhar_short_win,
            med_win=args.vhar_med_win,
            long_win=args.vhar_long_win,
        )
        logger.info(f"VHAR baseline activated (short={args.vhar_short_win}, med={args.vhar_med_win}, long={args.vhar_long_win}).")

    if args.use_vharq:
        models["VHARQ"] = VHARQBaseline(
            short_win=args.vhar_short_win,
            med_win=args.vhar_med_win,
            long_win=args.vhar_long_win,
        )
        logger.info(f"VHARQ baseline activated.")

    if args.use_harq_drd:
        models["HARQ-DRD"] = HARQDRDBaseline(
            short_win=args.har_short_win,
            med_win=args.har_med_win,
            long_win=args.har_long_win,
        )
        logger.info(f"HARQ-DRD baseline activated.")

    if args.use_semi_har:
        models["Semi-HAR"] = SemiHARBaseline(
            short_win=args.har_short_win,
            med_win=args.har_med_win,
            long_win=args.har_long_win,
        )
        logger.info(f"Semi-HAR baseline activated.")

    if args.use_semi_vhar:
        models["Semi-VHAR"] = SemiVHARBaseline(
            short_win=args.vhar_short_win,
            med_win=args.vhar_med_win,
            long_win=args.vhar_long_win,
        )
        logger.info(f"Semi-VHAR baseline activated.")

    if args.use_mheavy:
        models["MHEAVY"] = MHEAVYBaseline(
            short_win=args.vhar_short_win,
            med_win=args.vhar_med_win,
            long_win=args.vhar_long_win,
        )
        logger.info(f"MHEAVY baseline activated.")

    if args.use_chol_mf:
        models["CholMF"] = CholMFBaseline(
            short_win=args.vhar_short_win,
            med_win=args.vhar_med_win,
            long_win=args.vhar_long_win,
        )
        logger.info(f"CholMF baseline activated.")

    if args.use_har_drd_mf:
        models["HAR-DRD-MF"] = HARDRDMFBaseline(
            short_win=args.har_short_win,
            med_win=args.har_med_win,
            long_win=args.har_long_win,
        )
        logger.info(f"HAR-DRD-MF baseline activated.")

    if args.use_mle:
        models["MLE"] = MLEBaseline()
        logger.info("MLE baseline activated.")

    if args.use_ls:
        models["LS"] = LSBaseline()
        logger.info("LS (Ledoit-Wolf) baseline activated.")

    if args.use_qis:
        models["QIS"] = QISBaseline()
        logger.info("QIS (Non-linear Shrinkage) baseline activated.")

    if args.use_hist_avg_hy:
        models["HistAvgHY"] = HistoricalAverageBaseline()
        logger.info("Historical Average (HY) baseline activated.")

    if args.use_hist_avg_basic:
        models["HistAvgBasic"] = HistoricalBasicBaseline()
        logger.info("Historical Average (Basic sample covariance) baseline activated.")

    if args.use_oracle_avg:
        models["OracleAvg"] = AverageOracleBaseline()
        logger.info("Oracle Average baseline activated.")

    if args.use_prev_day_hy:
        models["PrevDayHY"] = PreviousDayHYBaseline()
        logger.info("PreviousDayHY (lag-1 rolling) baseline activated.")

    if args.use_identity:
        models["Identity"] = IdentityBaseline()
        logger.info("Identity baseline activated.")

    # =========================================================================
    # Realized-Kernel (HY-style) Baselines
    # =========================================================================
    if args.use_har_drd_hy:
        models["HAR-DRD-HY"] = HARDRDHYBaseline(
            short_win=args.har_short_win,
            med_win=args.har_med_win,
            long_win=args.har_long_win,
        )
        logger.info(f"HAR-DRD-HY baseline activated (short={args.har_short_win}, med={args.har_med_win}, long={args.har_long_win}).")

    if args.use_vhar_hy:
        models["VHAR-HY"] = VHARHYBaseline(
            short_win=args.vhar_short_win,
            med_win=args.vhar_med_win,
            long_win=args.vhar_long_win,
        )
        logger.info(f"VHAR-HY baseline activated (short={args.vhar_short_win}, med={args.vhar_med_win}, long={args.vhar_long_win}).")

    if args.use_dcc_garch_hy:
        models["DCC-GARCH-HY"] = DCCGARCHHYBaseline()
        logger.info("DCC-GARCH-HY baseline activated.")

    if args.use_ewma_hy:
        models["EWMA-HY"] = EWMAHYBaseline(alpha=args.ewma_alpha)
        logger.info(f"EWMA-HY baseline activated (alpha={args.ewma_alpha}).")

    if args.use_mle_hy:
        models["MLE-HY"] = MLEHYBaseline()
        logger.info("MLE-HY baseline activated.")

    if args.use_ls_hy:
        models["LS-HY"] = LSHYBaseline()
        logger.info("LS-HY (Ledoit-Wolf on RK covariance) baseline activated.")

    if args.use_qis_hy:
        models["QIS-HY"] = QISHYBaseline()
        logger.info("QIS-HY (RMT clipping on RK covariance) baseline activated.")

    if not models:
        logger.warning("No models activated! GraphTransformer is enabled by default, please ensure its checkpoint exists.")

    return models


def build_or_load_hy_rcov_series(
    fetcher, processor, args, mixed_assets, outright_assets, M, cache_manager,
    start_date: str, end_date: str, label: str,
) -> np.ndarray:
    """Compute non-overlapping HY realized-covariance series (one matrix per target_horizon bars).

    Each entry is lifted to outright space, per-bar normalised, and PSD-clipped
    identically to the dataset target so units match true_cov_ret in the backtest.

    Processes data file-by-file and checkpoints after each file so that an interrupted
    run can resume without restarting from scratch. Existing full caches are used as-is
    (backward compatible).

    Returns:
        rcovs: np.ndarray of shape (K, n_outright, n_outright), per-bar bps².
    """
    _hy_anchor_map = build_anchor_map(mixed_assets)
    key = cache_manager.make_stream_key(
        data=fetcher.data_path,
        start=start_date,
        end=end_date,
        bar=args.bar_size,
        base=args.target_size,
        mixed=",".join(sorted(mixed_assets)),
        outright=",".join(sorted(outright_assets)),
        version="hy_rcov_v1",
    )
    cache_path = Path(cache_manager.cache_dir) / f"hy_rcov_{label}_{key}.npz"
    partial_path = Path(cache_manager.cache_dir) / f"hy_rcov_{label}_{key}.partial.npz"

    # Full cache exists → use it (backward compatible with pre-existing caches)
    if cache_path.exists():
        logger.info(f"Loading HY rcov series ({label}) from cache: {cache_path}")
        data = np.load(cache_path)
        rcovs = data["rcovs"]
        logger.info(f"Loaded HY rcov series ({label}): shape={rcovs.shape}")
        return rcovs

    n_out = len(outright_assets)
    bar_dur_ns = int(pd.Timedelta(args.bar_size).value)

    # Get sorted file list so we can checkpoint per file
    file_paths = sorted(fetcher._filter_files_by_date(start_date, end_date))
    if not file_paths:
        logger.warning(f"No files found for HY series ({label}).")
        return np.empty((0, n_out, n_out), dtype=np.float64)

    # Load partial checkpoint if present
    completed_rcovs: list = []
    pending_bar_times = np.array([], dtype="datetime64[ns]")
    pending_tick_times = np.array([], dtype=np.int64)
    pending_tick_assets = np.array([], dtype=object)
    pending_tick_prices = np.array([], dtype=np.float64)
    start_file_idx = 0

    if partial_path.exists():
        try:
            ckpt = np.load(partial_path, allow_pickle=True)
            completed_rcovs = list(ckpt["rcovs"])
            pending_bar_times = ckpt["pending_bar_times"]
            pending_tick_times = ckpt["pending_tick_times"]
            pending_tick_assets = ckpt["pending_tick_assets"]
            pending_tick_prices = ckpt["pending_tick_prices"]
            start_file_idx = int(ckpt["next_file_idx"])
            logger.info(
                f"Resuming HY rcov ({label}): {len(completed_rcovs)} windows done, "
                f"continuing from file {start_file_idx}/{len(file_paths)}"
            )
        except Exception as exc:
            logger.warning(f"Partial checkpoint corrupt ({exc}); restarting from scratch.")
            completed_rcovs = []
            pending_bar_times = np.array([], dtype="datetime64[ns]")
            pending_tick_times = np.array([], dtype=np.int64)
            pending_tick_assets = np.array([], dtype=object)
            pending_tick_prices = np.array([], dtype=np.float64)
            start_file_idx = 0

    logger.info(f"Building HY rcov series ({label}) for {start_date} → {end_date} ...")

    for file_i, file_path in enumerate(tqdm(file_paths[start_file_idx:], desc=f"HY rcov {label}")):
        abs_file_idx = start_file_idx + file_i

        # Collect bar times and ticks from this single file
        file_bar_times_list: list = []
        file_tick_times_list: list = []
        file_tick_assets_list: list = []
        file_tick_prices_list: list = []

        file_fetcher = ArrowDataFetcher(
            data_path=file_path,
            max_tenors=fetcher.max_tenors,
            n_levels=getattr(fetcher, "n_levels", 10),
        )
        for raw_chunk in file_fetcher.iter_raw_data(start_date=start_date, end_date=end_date):
            ref_time = pd.Timestamp(raw_chunk["time"].iloc[0])
            asset_map = resolve_asset_map(ref_time)
            price_df, tick_df = processor._raw_to_bars_and_ticks(
                raw_chunk, mixed_assets, asset_map=asset_map
            )
            if price_df.empty:
                continue
            price_df = processor.clean_data(price_df, mixed_assets)
            file_bar_times_list.append(price_df.index.values)
            file_tick_times_list.append(tick_df.index.values.astype(np.int64))
            file_tick_assets_list.append(tick_df["asset_name"].values)
            file_tick_prices_list.append(tick_df["mid_price"].values)

        # Merge file data with the pending carry-over from the previous file
        if file_bar_times_list:
            file_bar_times = np.concatenate(file_bar_times_list)
            file_tick_times = np.concatenate(file_tick_times_list)
            file_tick_assets = np.concatenate(file_tick_assets_list)
            file_tick_prices = np.concatenate(file_tick_prices_list)

            all_bar_times = (
                np.concatenate([pending_bar_times, file_bar_times])
                if len(pending_bar_times) > 0 else file_bar_times
            )
            if len(pending_tick_times) > 0:
                all_tick_times = np.concatenate([pending_tick_times, file_tick_times])
                all_tick_assets = np.concatenate([pending_tick_assets, file_tick_assets])
                all_tick_prices = np.concatenate([pending_tick_prices, file_tick_prices])
                sort_idx = np.argsort(all_tick_times, kind="stable")
                all_tick_times = all_tick_times[sort_idx]
                all_tick_assets = all_tick_assets[sort_idx]
                all_tick_prices = all_tick_prices[sort_idx]
            else:
                all_tick_times = file_tick_times
                all_tick_assets = file_tick_assets
                all_tick_prices = file_tick_prices
        else:
            # Holiday / no data: carry pending state forward unchanged
            all_bar_times = pending_bar_times
            all_tick_times = pending_tick_times
            all_tick_assets = pending_tick_assets
            all_tick_prices = pending_tick_prices

        # Compute any newly complete windows from the combined bar sequence
        n_complete_local = len(all_bar_times) // args.target_size
        n_already = len(completed_rcovs)
        for i in range(n_complete_local):
            bar_start_ns = int(pd.Timestamp(all_bar_times[i * args.target_size]).value)
            if (i + 1) * args.target_size < len(all_bar_times):
                bar_end_ns = int(pd.Timestamp(all_bar_times[(i + 1) * args.target_size]).value)
            else:
                bar_end_ns = int(pd.Timestamp(all_bar_times[-1]).value) + bar_dur_ns

            lo = int(np.searchsorted(all_tick_times, bar_start_ns, side="left"))
            hi = int(np.searchsorted(all_tick_times, bar_end_ns,   side="left"))

            if hi <= lo:
                completed_rcovs.append(np.eye(n_out) * 1e-10)
                continue

            try:
                cov_mix = HayashiYoshidaEstimator.compute_covariance(
                    all_tick_times[lo:hi],
                    all_tick_assets[lo:hi],
                    all_tick_prices[lo:hi],
                    assets=mixed_assets,
                    anchor_map=_hy_anchor_map,
                )
                cov_out = M @ cov_mix @ M.T / args.target_size
                cov_out = HayashiYoshidaEstimator.make_psd(cov_out, method="clip")
            except Exception as exc:
                logger.warning(f"HY estimation failed for window {n_already + i}: {exc}. Using identity.")
                cov_out = np.eye(n_out) * 1e-10
            completed_rcovs.append(cov_out)

        # Update pending state: bars and ticks after the last consumed window
        consumed_bars = n_complete_local * args.target_size
        pending_bar_times = all_bar_times[consumed_bars:]
        if len(pending_bar_times) > 0:
            lo_pend = int(np.searchsorted(
                all_tick_times,
                int(pd.Timestamp(pending_bar_times[0]).value),
                side="left",
            ))
            pending_tick_times = all_tick_times[lo_pend:]
            pending_tick_assets = all_tick_assets[lo_pend:]
            pending_tick_prices = all_tick_prices[lo_pend:]
        else:
            pending_tick_times = np.array([], dtype=np.int64)
            pending_tick_assets = np.array([], dtype=object)
            pending_tick_prices = np.array([], dtype=np.float64)

        # Checkpoint after each file so an interrupted run can resume
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            partial_path,
            rcovs=(
                np.array(completed_rcovs, dtype=np.float64)
                if completed_rcovs else np.empty((0, n_out, n_out), dtype=np.float64)
            ),
            pending_bar_times=pending_bar_times,
            pending_tick_times=pending_tick_times,
            pending_tick_assets=pending_tick_assets,
            pending_tick_prices=pending_tick_prices,
            next_file_idx=np.int64(abs_file_idx + 1),
        )

    if not completed_rcovs:
        logger.warning(f"No bar data found for HY series ({label}). Returning empty array.")
        return np.empty((0, n_out, n_out), dtype=np.float64)

    rcovs_arr = np.array(completed_rcovs, dtype=np.float64)
    logger.info(f"HY rcov series ({label}): K={len(rcovs_arr)} base periods, shape={rcovs_arr.shape}")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, rcovs=rcovs_arr)
    logger.info(f"HY rcov series ({label}) cached: {cache_path}")

    # Remove partial checkpoint now that the final cache is written
    if partial_path.exists():
        partial_path.unlink()

    return rcovs_arr


def compute_cvar(values, alpha: float = 0.05, tail: str = "left") -> float:
    """Conditional Value-at-Risk (expected shortfall) at level alpha.

    tail="left":  mean of the worst alpha fraction (lowest values) — use for returns.
    tail="right": mean of the worst alpha fraction (highest values) — use for variance.
    NaNs are ignored (consistent with the np.nanmean used elsewhere in the tables).
    Returns np.nan if there are no finite values.
    """
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan
    if tail == "left":
        q = np.percentile(vals, 100.0 * alpha)
        return float(vals[vals <= q].mean())
    elif tail == "right":
        q = np.percentile(vals, 100.0 * (1.0 - alpha))
        return float(vals[vals >= q].mean())
    raise ValueError(f"tail must be 'left' or 'right', got {tail!r}")


def main(args):
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    heatmap_model_set = set(args.heatmap_models) if args.heatmap_models else set()

    # Training always uses args.arrow_path (dataset/)
    train_arrow_path = args.arrow_path
    if Path(train_arrow_path).is_dir():
        train_arrow_path = str(Path(train_arrow_path) / "*.arrow")
        logger.info(f"train_arrow_path resolved to: {train_arrow_path}")

    test_arrow_path = args.test_arrow_path
    if Path(test_arrow_path).is_dir():
        test_arrow_path = str(Path(test_arrow_path) / "*.arrow")
        logger.info(f"test_arrow_path resolved to: {test_arrow_path}")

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
    # Dataloader (Arrow-fetcher) cache: defaults to train.py's cache dir so
    # backtest reuses the chunks already populated during training.
    dataloader_cache_manager = CacheManager(cache_dir=args.cache_dir, cache_enabled=True)
    # All other caches (HY rcov series, train_returns, backtest checkpoint)
    # keep the original cwd-local ./.cache behavior.
    cache_manager = CacheManager(cache_enabled=True)
    

    outright_assets = list(OUTRIGHT_ASSETS)
    mixed_assets = list(MIXED_ASSETS)
    available_assets = outright_assets  # model-facing asset list (n=20, all single legs)
    n_assets = len(available_assets)
    logger.info(f"Outright assets ({n_assets}): {available_assets}")
    logger.info(f"Mixed HY inputs ({len(mixed_assets)}): {mixed_assets}")

    train_loader, _, _ = create_time_split_dataloaders(
        fetcher=fetcher,
        processor=processor,
        cache_manager=dataloader_cache_manager,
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
    _, _, test_loader = create_time_split_dataloaders(
        fetcher=test_fetcher,
        processor=processor,
        cache_manager=dataloader_cache_manager,
        mixed_assets=mixed_assets,
        outright_assets=outright_assets,
        train_start=args.test_start,
        train_end=args.test_end,
        test_start=args.test_start,
        test_end=args.test_end,
        n_splits=1,
        fold_idx=-1,
        batch_size=args.batch_size,
    )

    n_metals = args.n_metals
    n_tenors = args.n_tenors
    if n_metals * n_tenors != n_assets:
        n_metals = n_assets
        n_tenors = 1

    # Build all active models based on --use_* flags
    models = build_active_models(args, n_assets, n_metals, n_tenors, args.window_size, device)

    # Optionally load a VariancePredictor to replace true realized vol in pred_cov_ret
    variance_predictor = None
    if args.use_variance_predictor:
        vp_path = args.checkpoint_variance_predictor
        if vp_path and Path(vp_path).exists():
            logger.info(f"Loading VariancePredictor from {vp_path}...")
            vp_ckpt = torch.load(vp_path, map_location=device)
            vp_state = vp_ckpt["model_state_dict"]
            vp_params = vp_ckpt.get("model_params", {})
            vp_n_features = vp_state["time_encoder.weight_ih_l0"].shape[1]
            variance_predictor = VariancePredictor(
                n_metals=n_metals,
                n_tenors=n_tenors,
                window_size=args.window_size,
                d_model=vp_params.get("d_model", 64),
                n_features=vp_n_features,
                device=device,
            )
            variance_predictor.load_state_dict(vp_state)
            variance_predictor.to(device).eval()
            logger.info("VariancePredictor loaded successfully.")
        else:
            logger.warning(
                f"VariancePredictor checkpoint not found at '{vp_path}', "
                "falling back to true realized vol."
            )

    joint_variance_predictor = None
    if args.use_joint_variance_predictor:
        jvp_path = args.checkpoint_joint_variance_predictor
        if jvp_path and Path(jvp_path).exists():
            logger.info(f"Loading GraphTransformerJoint as joint variance predictor from {jvp_path}...")
            jvp_ckpt = torch.load(jvp_path, map_location=device)
            jvp_state = jvp_ckpt["model_state_dict"]
            jvp_n_features = jvp_state["time_encoder.weight_ih_l0"].shape[1]
            # total_jvp_input = jvp_state["time_encoder.weight_ih_l0"].shape[1]
            # patch_size = getattr(args, 'patch_size', 24) 
            # jvp_n_features = total_jvp_input // patch_size
            
            joint_variance_predictor = GraphTransformerJoint(
                n_metals=n_metals,
                n_tenors=n_tenors,
                window_size=args.window_size,
                d_model=64,
                n_head=4,
                l_max=60,
                n_features=jvp_n_features,
                device=device,
            )
            joint_variance_predictor.load_state_dict(jvp_state)
            joint_variance_predictor.to(device).eval()
            logger.info("Joint variance predictor (GraphTransformerJoint) loaded successfully.")
        else:
            logger.warning(
                f"Joint variance predictor checkpoint not found at '{jvp_path}', "
                "falling back to true realized vol."
            )

    # Optionally load a learned eigenvalue-shrinkage net to post-process one
    # model's predicted covariance (default target: GraphTransformerJoint).
    eigen_shrinkage_model = None
    if args.use_eigen_shrinkage:
        es_path = args.checkpoint_eigen_shrinkage
        if es_path and Path(es_path).exists():
            logger.info(f"Loading EigenShrinkageNet from {es_path}...")
            es_ckpt = torch.load(es_path, map_location=device)
            es_cfg = {k: v for k, v in es_ckpt.get("config", {}).items() if k != "name"}
            eigen_shrinkage_model = EigenShrinkageNet(**es_cfg).to(device)
            eigen_shrinkage_model.load_state_dict(es_ckpt["model_state_dict"])
            eigen_shrinkage_model.eval()
            logger.info(f"EigenShrinkageNet loaded; post-processing '{args.eigen_shrinkage_model}'.")
        else:
            logger.warning(
                f"Eigen-shrinkage checkpoint not found at '{es_path}', "
                "skipping post-processing."
            )

    if not models:
        raise ValueError(
            "No models could be loaded. Check your --use_* flags and checkpoint paths."
        )

    # ------------------------------------------------------------------
    # Fit baselines on training data
    # ------------------------------------------------------------------
    logger.info("Fitting baselines on training data...")

    # Determine which baselines need continuous returns
    _tr_cache_key = cache_manager.make_stream_key(
        data=fetcher.data_path,
        start=args.train_start,
        end=args.train_end,
        mixed=",".join(sorted(mixed_assets)),
        outright=",".join(sorted(outright_assets)),
        bar=args.bar_size,
        version="v5_spread_recon",
    )
    _tr_cache_path = Path(cache_manager.cache_dir) / f"train_returns_{_tr_cache_key}.npz"

    _online_refinable = (HARDRDBaseline, VHARBaseline, DCCGARCHBaseline,
                         HARDRDHYBaseline, VHARHYBaseline, DCCGARCHHYBaseline,
                         SemiHARBaseline, SemiVHARBaseline, CholMFBaseline, HARDRDMFBaseline)

    needs_returns = any(
        isinstance(m, (DCCGARCHBaseline, HARDRDBaseline, VHARBaseline, HistoricalBasicBaseline,
                       DCCGARCHHYBaseline, HARDRDHYBaseline, VHARHYBaseline,
                       SemiHARBaseline, SemiVHARBaseline, CholMFBaseline, HARDRDMFBaseline))
        for m in models.values()
    )
    if (args.online_refit_interval > 0 or args.dcc_refit_interval > 0) and any(
        isinstance(m, _online_refinable) for m in models.values()
    ):
        needs_returns = True

    train_returns = None

    if needs_returns:
        loaded_from_cache = False
        if not args.no_cache_train_returns and _tr_cache_path.exists():
            logger.info(f"Loading train_returns from cache: {_tr_cache_path}")
            train_returns = np.load(_tr_cache_path)["train_returns"]
            logger.info(f"Loaded train_returns from cache, shape: {train_returns.shape}")
            loaded_from_cache = True

        if not loaded_from_cache:
            from artic_lake.data.reconstruction import reconstruct_outright_prices
            _tr_partial_path = _tr_cache_path.with_name(
                _tr_cache_path.name.replace(".npz", ".partial.npz")
            )
            _TR_CKPT_EVERY = 100   # save partial checkpoint every N processed chunks

            # Load partial checkpoint if present (timestamp-based fast-forward, same
            # strategy as CacheManager.iter_cached — avoids per-file ArrowDataFetcher
            # overhead that made the previous implementation ~100x slower).
            acc_times: list = []
            acc_prices: list = []
            _tr_last_time: "pd.Timestamp | None" = None
            _tr_chunk_count = 0

            if _tr_partial_path.exists():
                try:
                    ckpt = np.load(_tr_partial_path, allow_pickle=True)
                    acc_times   = [pd.Timestamp(t) for t in ckpt["times"].tolist()]
                    acc_prices  = [ckpt["prices"]]
                    _tr_last_time = pd.Timestamp(str(ckpt["last_time"]))
                    logger.info(
                        f"Resuming train_returns: {len(acc_times)} bars accumulated, "
                        f"fast-forwarding past {_tr_last_time}"
                    )
                except Exception as _exc:
                    logger.warning(f"Partial train_returns checkpoint corrupt ({_exc}); restarting.")
                    acc_times, acc_prices, _tr_last_time = [], [], None

            logger.info("Extracting training returns for baseline fitting...")
            for raw_chunk in tqdm(fetcher.iter_raw_data(
                start_date=args.train_start, end_date=args.train_end
            )):
                # Fast-forward: skip chunks already processed — no pandas work needed.
                if _tr_last_time is not None:
                    chunk_end = pd.Timestamp(raw_chunk["time"].iloc[-1])
                    if chunk_end <= _tr_last_time:
                        continue

                ref_time = pd.Timestamp(raw_chunk["time"].iloc[0])
                asset_map = resolve_asset_map(ref_time)
                price_df, _ = processor._raw_to_bars_and_ticks(
                    raw_chunk, mixed_assets, asset_map=asset_map
                )
                if not price_df.empty:
                    clean_df = processor.clean_data(price_df, mixed_assets)
                    chunk = (
                        clean_df["mid_price"]
                        if isinstance(clean_df.columns, pd.MultiIndex)
                        else clean_df
                    )
                    acc_times.extend(chunk.index.tolist())
                    acc_prices.append(chunk[mixed_assets].values)
                    _tr_last_time = chunk.index[-1]

                _tr_chunk_count += 1
                if _tr_chunk_count % _TR_CKPT_EVERY == 0 and acc_times:
                    _tr_partial_path.parent.mkdir(parents=True, exist_ok=True)
                    _tr_partial_tmp = _tr_partial_path.with_suffix(".tmp.npz")
                    try:
                        np.savez(
                            _tr_partial_tmp,
                            times=np.array([str(t) for t in acc_times]),
                            prices=np.concatenate(acc_prices),
                            last_time=str(_tr_last_time),
                        )
                        _tr_partial_tmp.replace(_tr_partial_path)
                    except Exception as _exc:
                        logger.warning(f"Failed to save train_returns partial checkpoint: {_exc}")

            # Compute returns from the fully accumulated price matrix.
            if acc_times and acc_prices:
                all_prices   = np.concatenate(acc_prices)
                all_times    = pd.DatetimeIndex(acc_times)
                mixed_prices = pd.DataFrame(all_prices, index=all_times, columns=mixed_assets)
                mixed_prices = mixed_prices[~mixed_prices.index.duplicated()].sort_index()

                mixed_arr    = mixed_prices[mixed_assets].values
                outright_arr = reconstruct_outright_prices(mixed_arr, mixed_assets, outright_assets)
                mi = pd.MultiIndex.from_product([["mid_price"], outright_assets])
                train_prices = pd.DataFrame(outright_arr, index=mixed_prices.index, columns=mi)

                train_ret_df = processor.compute_price_diffs(
                    train_prices, anchor_map=build_anchor_map(outright_assets)
                )
                if isinstance(train_ret_df.columns, pd.MultiIndex):
                    train_ret_df = train_ret_df["mid_price"]
                train_returns = train_ret_df.values
                logger.info(f"Training returns shape: {train_returns.shape}")

                _tr_cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(_tr_cache_path, train_returns=train_returns)
                logger.info(f"train_returns saved to cache: {_tr_cache_path}")

                if _tr_partial_path.exists():
                    _tr_partial_path.unlink()

    if train_returns is None and needs_returns:
        raise Exception("Train return is empty")

    # Build/load HY realized-covariance series for HY model variants
    _hy_series_types = (HARDRDHYBaseline, VHARHYBaseline)
    needs_hy_series = any(isinstance(m, _hy_series_types) for m in models.values())
    hy_train_rcovs: Optional[np.ndarray] = None
    hy_test_rcovs:  Optional[np.ndarray] = None
    if needs_hy_series:
        _hy_test_fetcher = test_fetcher if test_arrow_path != train_arrow_path else fetcher
        hy_train_rcovs = build_or_load_hy_rcov_series(
            fetcher, processor, args, mixed_assets, outright_assets, M, cache_manager,
            start_date=args.train_start, end_date=args.train_end, label="train",
        )
        hy_test_rcovs = build_or_load_hy_rcov_series(
            _hy_test_fetcher, processor, args, mixed_assets, outright_assets, M, cache_manager,
            start_date=args.test_start, end_date=args.test_end, label="test",
        )
        logger.info(
            f"HY rcov series ready: train K={len(hy_train_rcovs)}, test K={len(hy_test_rcovs)}"
        )

    for model_name, model in models.items():
        # HY subclass checks must come before parent-class checks (isinstance matches parents too)
        if isinstance(model, HARDRDHYBaseline):
            if hy_train_rcovs is not None and len(hy_train_rcovs) > 0:
                model.fit_rcov(hy_train_rcovs, args.target_size)
                logger.info("HAR-DRD-HY fitted on tick-level HY series")
            elif train_returns is not None:
                model.fit(train_returns)
                logger.info("HAR-DRD-HY fitted (fallback: bar returns)")
        elif isinstance(model, VHARHYBaseline):
            if hy_train_rcovs is not None and len(hy_train_rcovs) > 0:
                model.fit_rcov(hy_train_rcovs, args.target_size)
                logger.info("VHAR-HY fitted on tick-level HY series")
            elif train_returns is not None:
                model.fit(train_returns)
                logger.info("VHAR-HY fitted (fallback: bar returns)")
        elif isinstance(model, DCCGARCHBaseline) and train_returns is not None:
            model.fit(train_returns)
            logger.info("DCC-GARCH fitted")
        elif isinstance(model, HARDRDBaseline) and train_returns is not None:
            model.fit(train_returns)
            logger.info("HARDRD fitted")
        elif isinstance(model, VHARBaseline) and train_returns is not None:
            model.fit(train_returns)
            logger.info("VHAR fitted")
        elif isinstance(model, HistoricalAverageBaseline):
            model.fit(train_loader)
            logger.info("HISTORICAL AVERAGE fitted")
        elif isinstance(model, HistoricalBasicBaseline):
            if train_returns is not None:
                model.fit(train_returns)
                logger.info("HISTORICAL BASIC  fitted")
        elif isinstance(model, AverageOracleBaseline):
            model.fit_oracle(test_loader)
            logger.info("AVERAGE ORACLE fitted")
        # DCCGARCHHYBaseline inherits DCCGARCHBaseline → already caught above
        elif isinstance(model, DCCGARCHHYBaseline) and train_returns is not None:
            model.fit(train_returns)
            logger.info("DCC-GARCH-HY fitted")
        # New HAR-Q / Semi-HAR family (VHARQBaseline and HARQDRDBaseline inherit from
        # VHARBaseline / HARDRDBaseline so they are already handled above via isinstance)
        elif isinstance(model, SemiHARBaseline) and train_returns is not None:
            model.fit(train_returns)
            logger.info("Semi-HAR fitted")
        elif isinstance(model, SemiVHARBaseline) and train_returns is not None:
            model.fit(train_returns)
            logger.info("Semi-VHAR fitted")
        elif isinstance(model, CholMFBaseline) and train_returns is not None:
            model.fit(train_returns)
            logger.info("CholMF fitted")
        elif isinstance(model, HARDRDMFBaseline) and train_returns is not None:
            model.fit(train_returns)
            logger.info("HAR-DRD-MF fitted")
    logger.info("Baseline fitting complete.")

    # Online re-fit buffer: expanding window of train + test returns seen so far
    _har_vhar_types = (HARDRDBaseline, VHARBaseline, HARDRDHYBaseline, VHARHYBaseline,
                       SemiHARBaseline, SemiVHARBaseline, CholMFBaseline, HARDRDMFBaseline)
    _dcc_types = (DCCGARCHBaseline, DCCGARCHHYBaseline)
    _has_online_har = (
        args.enable_online_refit
        and args.online_refit_interval > 0
        and any(isinstance(m, _har_vhar_types) for m in models.values())
    )
    _has_online_dcc = (
        args.enable_online_refit
        and args.dcc_refit_interval > 0
        and any(isinstance(m, _dcc_types) for m in models.values())
    )
    # Continuous bps returns buffer (same units as train_returns / targets). Used
    # both for online re-fit AND as the deep-history source for the HAR/VHAR family
    # when window_size < long_win, so it must exist even when re-fit is disabled.
    _needs_returns_buffer = train_returns is not None and (
        any(isinstance(m, _har_vhar_types) for m in models.values()) or _has_online_dcc
    )
    online_returns_buffer = None
    if _needs_returns_buffer:
        online_returns_buffer = train_returns.copy()
        logger.info(f"Returns buffer initialized (bps). Initial shape: {online_returns_buffer.shape}")

    sample_idx = 0
    ground_truth_corrs_list = []  # For paired heatmaps
    vol_pred_list = []   # Collected when vol_mode uses a predictor model
    vol_true_list = []
    sample_timestamps = []  # Per-sample "as-of" timestamp (end of target window)
    logger.info("Starting backtest loop over test_loader...")

    # Initialize metrics for all models
    metrics = {
        "ground_truth": {"vars": [], "rets": [], "weights": []},
        "equal_weight": {"vars": [], "rets": [], "weights": []},
    }

    # Add metrics for each active model
    for model_name in models.keys():
        metrics[model_name] = {
            "vars": [], "rets": [], "weights": [],
            "frob_err": [], "rmse_err": [], "mae_err": [],
            "cov_frob_err": [], "cov_rmse_err": [], "cov_mae_err": [], "cov_qlike": [],
            "predicted_covs": [], "predicted_corrs": [],
        }

    timing = {model_name: [] for model_name in models.keys()}

    def get_frob_err(pred_c, true_c):
        # Frobenius norm of the prediction error vs. the target matrix.
        return np.linalg.norm(pred_c - true_c, ord="fro")

    def get_rmse_err(pred_c, true_c):
        mask = ~np.eye(pred_c.shape[0], dtype=bool)
        return np.sqrt(np.mean((pred_c[mask] - true_c[mask]) ** 2))

    def get_mae_err(pred_c, true_c):
        # Mean Absolute Error over off-diagonal entries vs. the target.
        # Uses the same off-diagonal mask as get_rmse_err so the two are
        # directly comparable (guaranteeing RMSE >= MAE on the same elements).
        mask = ~np.eye(pred_c.shape[0], dtype=bool)
        return np.mean(np.abs(pred_c[mask] - true_c[mask]))

    def get_qlike(pred_c, true_c):
        """Multivariate QLIKE (Quasi-Likelihood) loss.

        L(H, Sigma) = tr(H^-1 Sigma) - log|H^-1 Sigma| - N, where H is the
        forecast (pred_c) and Sigma the realized target (true_c). It is >= 0 and
        equals 0 iff H == Sigma. Both matrices are symmetrized and regularized
        with a trace-scaled jitter so near-singular realized covariances do not
        blow the loss up to +/-inf.
        """
        n = pred_c.shape[0]
        H = 0.5 * (pred_c + pred_c.T)
        S = 0.5 * (true_c + true_c.T)
        jitter_h = 1e-10 * (np.trace(H) / n + 1e-16)
        jitter_s = 1e-10 * (np.trace(S) / n + 1e-16)
        H = H + jitter_h * np.eye(n)
        S = S + jitter_s * np.eye(n)
        try:
            X = np.linalg.solve(H, S)              # H^-1 Sigma
            trace_term = np.trace(X)
            _, logdet_h = np.linalg.slogdet(H)
            _, logdet_s = np.linalg.slogdet(S)
            return float(trace_term - (logdet_s - logdet_h) - n)
        except np.linalg.LinAlgError:
            return np.nan

    sample_idx = 0

    # Pre-compute anchor mapping for spread-contract return normalisation.
    # anchor_idx[j] gives the index of asset j's anchor in available_assets.
    _anchor_map = build_anchor_map(available_assets)
    _anchor_idx = np.array([available_assets.index(_anchor_map.get(a, a)) for a in available_assets])

    # --- Backtest progress checkpoint ---
    # Key is derived from parameters that affect computation; cosmetic flags are excluded.
    _ckpt_key = cache_manager.make_stream_key(
        test_data=str(args.test_arrow_path),
        test_start=args.test_start,
        test_end=args.test_end,
        bar=args.bar_size,
        target=str(args.target_size),
        stride=str(args.stride),
        window=str(args.window_size),
        weight_mode=args.weight_mode,
        vol_mode=args.vol_mode,
        models=",".join(sorted(models.keys())),
        # Model weights affect every prediction: include all checkpoint paths so
        # swapping a .pt file invalidates the cached results.
        ckpts=",".join(
            f"{k}={getattr(args, k)}"
            for k in sorted(vars(args))
            if k.startswith("checkpoint_") and getattr(args, k)
        ),
        version="backtest_ckpt_v2",
    )
    _ckpt_dir = Path(cache_manager.cache_dir)
    _ckpt_complete_path = _ckpt_dir / f"backtest_complete_{_ckpt_key}.pkl"
    _ckpt_partial_path  = _ckpt_dir / f"backtest_partial_{_ckpt_key}.pkl"
    _ckpt_interval = getattr(args, "backtest_checkpoint_interval", 50)
    _backtest_complete = False
    _resume_from = 0

    # Try complete cache first (previous full run).
    if _ckpt_interval >= 0 and _ckpt_complete_path.exists():
        try:
            with open(_ckpt_complete_path, "rb") as _f:
                _ckpt_data = pickle.load(_f)
            metrics                 = _ckpt_data["metrics"]
            ground_truth_corrs_list = _ckpt_data["ground_truth_corrs_list"]
            vol_pred_list           = _ckpt_data["vol_pred_list"]
            vol_true_list           = _ckpt_data["vol_true_list"]
            timing                  = _ckpt_data["timing"]
            sample_timestamps       = _ckpt_data.get("sample_timestamps", [])
            sample_idx              = _ckpt_data["sample_idx"]
            _backtest_complete = True
            logger.info(
                f"Loaded complete backtest results from cache ({sample_idx} samples): "
                f"{_ckpt_complete_path}"
            )
        except Exception as _exc:
            logger.warning(f"Complete backtest cache corrupt ({_exc}); re-running.")

    # Fall back to partial checkpoint (interrupted run).
    if not _backtest_complete and _ckpt_interval >= 0 and _ckpt_partial_path.exists():
        try:
            with open(_ckpt_partial_path, "rb") as _f:
                _ckpt_data = pickle.load(_f)
            metrics                 = _ckpt_data["metrics"]
            ground_truth_corrs_list = _ckpt_data["ground_truth_corrs_list"]
            vol_pred_list           = _ckpt_data["vol_pred_list"]
            vol_true_list           = _ckpt_data["vol_true_list"]
            timing                  = _ckpt_data["timing"]
            sample_timestamps       = _ckpt_data.get("sample_timestamps", [])
            online_returns_buffer   = _ckpt_data.get("online_returns_buffer", online_returns_buffer)
            _resume_from            = _ckpt_data["sample_idx"]
            logger.info(f"Resuming backtest from sample {_resume_from}: {_ckpt_partial_path}")
            if _resume_from > 0 and any(hasattr(_m, "update") for _m in models.values()):
                logger.info(
                    f"Stateful models detected — replaying {_resume_from} update() calls "
                    "during fast-forward (no model inference)."
                )
        except Exception as _exc:
            logger.warning(f"Partial backtest checkpoint corrupt ({_exc}); restarting from scratch.")
            _resume_from = 0

    for batch_x, batch_y, batch_v, batch_ps, batch_pe, batch_t in ([] if _backtest_complete else tqdm(test_loader)):
        # batch_x: (B, window, n_assets) or (B, window, n_assets, n_features)
        # batch_y: (B, n_assets, n_assets) - HY correlation from target period
        # batch_v: (B, n_assets) - log-return / semi-elasticity vol from target period
        # batch_ps: (B, n_assets) - mid-price at target period start
        # batch_pe: (B, n_assets) - mid-price at target period end

        for i in range(batch_x.shape[0]):
            # Fast-forward already-processed samples: replay stateful updates only.
            if sample_idx < _resume_from:
                _skip_corr = batch_y[i].cpu().numpy()
                for _m in models.values():
                    if hasattr(_m, "update"):
                        _m.update(_skip_corr)
                sample_timestamps.append(pd.Timestamp(int(batch_t[i])))
                sample_idx += 1
                continue

            x_i = batch_x[i].unsqueeze(0).to(device)   # (1, window, ...)
            y_i = batch_y[i]                             # (n_assets, n_assets)
            v_i = batch_v[i]                             # (n_assets,)

            # Target period's HY volatility (log-return / semi-elasticity units)
            target_vol = v_i.cpu().numpy()
            target_vol = np.clip(target_vol, a_min=1e-8, a_max=None)

            true_corr_mat = y_i.cpu().numpy()
            if heatmap_model_set:
                ground_truth_corrs_list.append(true_corr_mat)

            # Prepare input for baselines (handle both 3D and 4D inputs)
            x_for_baselines = x_i[..., 0] if x_i.dim() == 4 else x_i

            # D_pred: diagonal vol matrix used to build predicted covariance.
            # When a VariancePredictor is loaded, use its forecast; otherwise
            # fall back to true realized vol (preserves existing behavior).
            if args.vol_mode == "variance_predictor":
                if variance_predictor is None:
                    raise ValueError(...)
                with torch.no_grad():
                    pred_vol = variance_predictor.predict(x_i).numpy()[0]
                
                # Liquidity filter: if historical vol of asset is below dead-water threshold,
                # the asset has no real risk in this period — override model output.
                if x_i.dim() == 4:
                    returns_window = x_i[0, :, :, 0].cpu().numpy() / FEATURE_RETURN_SCALE
                else:
                    returns_window = x_i[0].cpu().numpy() / FEATURE_RETURN_SCALE
                hist_vol = np.nanstd(returns_window, axis=0)
                
                # Dead water: replace model prediction with historical (will be ~0)
                DEAD_THRESHOLD = 1e-4
                is_dead = hist_vol < DEAD_THRESHOLD
                pred_vol = np.where(is_dead, np.maximum(hist_vol, 1e-8), pred_vol)
                
                pred_vol = np.clip(pred_vol, a_min=1e-8, a_max=None)
                D_pred = np.diag(pred_vol)
            elif args.vol_mode == "joint_variance_predictor":
                if joint_variance_predictor is None:
                    raise ValueError("--vol_mode joint_variance_predictor requires --use_joint_variance_predictor and a valid --checkpoint_joint_variance_predictor")
                with torch.no_grad():
                    joint_variance_predictor.predict(x_i)  # forward() caches last_pred_var
                    pred_vol = joint_variance_predictor.last_pred_var.cpu().numpy()[0]  # (n_assets,)
                pred_vol = np.clip(pred_vol, a_min=1e-8, a_max=None)
                D_pred = np.diag(pred_vol)
            elif args.vol_mode == "oracle":
                D_pred = np.diag(target_vol)
            else:  # "historical" — default, no oracle info
                # std of log-returns over the input window; feature 0 scaled by FEATURE_RETURN_SCALE
                if x_i.dim() == 4:
                    returns_window = x_i[0, :, :, 0].cpu().numpy()   # (window, n_assets)
                else:
                    returns_window = x_i[0].cpu().numpy()              # (window, n_assets)
                rw = x_i[0, :, :, 0].cpu().numpy() * CH0_INPUT_SCALE        # (window, n_mixed), bps
                cov_mixed = np.cov(rw, rowvar=False)                        # per-bar 样本协方差 (mixed 空间)
                cov_out   = M @ cov_mixed @ M.T                            # lift 到 outright 腿
                hist_vol  = np.sqrt(np.clip(np.diag(cov_out), 1e-16, None)) # per-bar bps vol —— 已与 target V 同尺度
                # # nanstd handles NaN entries from not-yet-traded futures contracts
                # hist_vol = np.nanstd(returns_window, axis=0) * (FEATURE_RETURN_SCALE * 100)
                # # Scale per-bar vol to target-period vol: σ_T = σ_bar * sqrt(T)
                # hist_vol = hist_vol * np.sqrt(args.target_size)
                # Assets with no window data (NaN or zero) get the max observed vol,
                # so GMV assigns them near-zero weight instead of infinite weight
                no_data_mask = ~np.isfinite(hist_vol) | (hist_vol < 1e-8)
                if no_data_mask.any() and (~no_data_mask).any():
                    hist_vol[no_data_mask] = hist_vol[~no_data_mask].max()
                hist_vol = np.clip(hist_vol, a_min=1e-8, a_max=None)
                D_pred = np.diag(hist_vol)

            # Collect vol predictions for Table 3 / variance diagnostics plots (all modes).
            vol_pred_list.append(np.diag(D_pred).copy())
            vol_true_list.append(target_vol.copy())

            # Visualize attention graph on first sample (GraphTransformer or GraphFactorTransformer)
            _attn_key = next(
                (k for k in ("GraphTransformer", "GraphFactorTransformer") if k in models and hasattr(models[k], "last_attention")),
                None,
            )
            if sample_idx == 0 and _attn_key is not None:
                try:
                    out_dir = Path("data_metals")
                    out_dir.mkdir(parents=True, exist_ok=True)
                    plotter.plot_learned_graph_transformer(
                        attention_matrix=models[_attn_key].last_attention,
                        asset_names=available_assets,
                        save_path=out_dir / "learned_lead_lag_graph.png",
                    )
                    logger.info("Learned graph visualized based on the first test sample.")
                except Exception as e:
                    logger.error(f"Failed to visualize learned graph: {e}")

            # ---- Real-price P&L computation ----
            # Raw LME prices are stored as nano-USD/tonne (integer * 1e-9).
            # Divide by 1e9 to convert to USD/tonne.
            PRICE_SCALE = 1e9
            p_start = batch_ps[i].cpu().numpy() / PRICE_SCALE
            p_end = batch_pe[i].cpu().numpy() / PRICE_SCALE

            # For illiquid contracts with no price data:
            # - if p_start is NaN, force p_end = p_start fallback too → return = 0
            # - if only p_end is NaN, set p_end = p_start → return = 0
            # This prevents a NaN start price paired with a real end price
            # from generating a spurious return of (real_price / 1.0 - 1) ≈ 1e4.
            nan_start_mask = np.isnan(p_start)
            if nan_start_mask.any():
                logger.warning(f"Sample {sample_idx}: NaN p_start for {[available_assets[j] for j in np.where(nan_start_mask)[0]]}, zeroing return.")
            p_start = np.where(nan_start_mask, 1.0, p_start)
            p_end = np.where(nan_start_mask, p_start, p_end)   # force return=0 for NaN-start assets
            p_end = np.where(np.isnan(p_end), p_start, p_end)  # also handle NaN-only p_end

            # Distinguish spread vs outright contracts
            spread_mask = np.array(['-' in name for name in available_assets])
            outright_mask = ~spread_mask

            # Anchor-normalised actual target-period returns, scaled to bps.
            # Outright:  (P_end - P_start) / P_start * BPS_SCALE
            # Spread:   (S_end - S_start) / P_anchor_start * BPS_SCALE
            anchor_p_start = p_start[_anchor_idx]
            # Guard against NaN/zero anchor prices
            anchor_p_start = np.where(
                np.isfinite(anchor_p_start) & (np.abs(anchor_p_start) > 1e-12),
                anchor_p_start, 1.0,
            )

            actual_return = np.zeros(n_assets)
            actual_return[outright_mask] = (p_end[outright_mask] - p_start[outright_mask]) / p_start[outright_mask]
            actual_return[spread_mask] = (p_end[spread_mask] - p_start[spread_mask]) / anchor_p_start[spread_mask]
            actual_return *= RETURN_BPS_SCALE

            # Return-space covariance in bps², consistent with actual_return.
            # target_vol is the HY-realized bps vol over the target period,
            # so D_ret @ corr @ D_ret has units bps² — same as actual_return
            # squared, making variance and return comparable.
            target_vol = np.clip(target_vol, a_min=1e-8, a_max=None)
            D_ret = np.diag(target_vol)
            true_cov_ret = D_ret @ true_corr_mat @ D_ret

            # Initialize results dictionary for this sample
            _gt_w = get_min_variance_weights(true_cov_ret, mode=args.weight_mode, max_leverage=args.max_leverage)
            vars_res = {"ground_truth": compute_portfolio_variance(_gt_w, true_cov_ret)}
            rets_res = {"ground_truth": compute_portfolio_return(_gt_w, actual_return)}
            weights_res = {"ground_truth": _gt_w}

            # --- Online re-fit: append new bars and re-fit statistical models ---
            if online_returns_buffer is not None:
                # ch0 (x_for_baselines) is stored as bps_return / CH0_INPUT_SCALE;
                # multiply by CH0_INPUT_SCALE to recover bps returns (train_returns units).
                new_bars = x_for_baselines[0, -args.stride:, :].cpu().numpy() * CH0_INPUT_SCALE
                online_returns_buffer = np.vstack([online_returns_buffer, new_bars])

                if _has_online_har and sample_idx % args.online_refit_interval == 0:
                    for _mn, _m in models.items():
                        if isinstance(_m, _har_vhar_types):
                            try:
                                _m.fit(online_returns_buffer)
                            except Exception as e:
                                logger.warning(f"Online re-fit failed for {_mn} at step {sample_idx}: {e}")

                if _has_online_dcc and sample_idx % args.dcc_refit_interval == 0:
                    for _mn, _m in models.items():
                        if isinstance(_m, _dcc_types):
                            try:
                                _m.fit(online_returns_buffer)
                                logger.debug(f"DCC re-fit at step {sample_idx} for {_mn}")
                            except Exception as e:
                                logger.warning(f"DCC online re-fit failed for {_mn} at step {sample_idx}: {e}")

            # All econometric baselines are calibrated in bps (train_returns units);
            # recover bps from ch0 (= bps / CH0_INPUT_SCALE) before feeding predict().
            win_bps = (x_for_baselines[0] * CH0_INPUT_SCALE).cpu().numpy()  # (window, n_assets), bps

            # Run inference for all active models
            for model_name, model in models.items():
                try:
                    # HY series path: bypass bar-returns predict for HY-rcov model variants
                    _is_hy_rcov = (
                        isinstance(model, _hy_series_types)
                        and hy_train_rcovs is not None
                        and len(hy_train_rcovs) > 0
                        and hy_test_rcovs is not None
                    )
                    if _is_hy_rcov:
                        k_done = (sample_idx * args.stride) // args.target_size
                        k_long_hy = model.long_win // args.target_size + 1
                        test_sl = hy_test_rcovs[:k_done]
                        if k_done > 0:
                            combined = np.concatenate(
                                [hy_train_rcovs[-k_long_hy:], test_sl], axis=0
                            )[-k_long_hy:]
                        else:
                            combined = hy_train_rcovs[-k_long_hy:]
                        _t0 = time.perf_counter()
                        pred_raw = model.predict_rcov(combined, args.target_size)
                        timing[model_name].append((time.perf_counter() - _t0) * 1000)
                    else:
                        # All models should have predict() method returning (batch, n_assets, n_assets)
                        if isinstance(model, torch.nn.Module):
                            input_x = x_i                       # neural: keep the trained input scale
                        elif isinstance(model, _har_vhar_types):
                            # Deep-history econometric: feed the most-recent long_win bars in bps.
                            L = model.long_win
                            if win_bps.shape[0] >= L:
                                hist = win_bps[-L:]
                            else:
                                # window_size < long_win: prepend buffer history to reach long_win
                                pad_n = L - win_bps.shape[0]
                                if online_returns_buffer is not None and online_returns_buffer.shape[0] >= pad_n:
                                    pad = online_returns_buffer[-pad_n:]
                                else:
                                    pad = np.zeros((pad_n, win_bps.shape[1]), dtype=win_bps.dtype)
                                hist = np.vstack([pad, win_bps])
                            input_x = torch.from_numpy(hist[None].astype(np.float32))
                        else:
                            # Window econometric (QIS/LS/MLE/EWMA/DCC/...): bps window.
                            input_x = x_for_baselines * CH0_INPUT_SCALE
                        with torch.no_grad():
                            _t0 = time.perf_counter()
                            pred_output = model.predict(input_x)
                            if device == "cuda":
                                torch.cuda.synchronize()
                            timing[model_name].append((time.perf_counter() - _t0) * 1000)
                            if isinstance(pred_output, torch.Tensor):
                                pred_raw = pred_output.cpu().numpy()[0]
                            else:
                                pred_raw = pred_output[0]

                    is_cov_model = _is_hy_rcov or getattr(model, "output_type", "correlation") == "covariance"
                    if is_cov_model:
                        # Keep cov-model output PER-BAR bps^2 so it matches
                        # true_cov_ret (processor divides the HY cov by
                        # target_horizon) and the correlation-model path (per-bar
                        # D_pred). Do NOT lift by target_size here — that put cov
                        # models ~target_horizon× above the truth and inflated
                        # cov_frob_err / cov_rmse_err by the same factor.
                        if isinstance(model, torch.nn.Module):
                            # Neural cov output is in (return * FEATURE_RETURN_SCALE)^2 per-bar.
                            scale = 1.0 / (FEATURE_RETURN_SCALE ** 2)
                        else:
                            # Econometric models consume bps returns → pred_raw already per-bar bps^2.
                            scale = 1.0
                        pred_cov_ret = pred_raw * scale
                        # Back-extract correlation for cross-model comparable error metrics
                        pred_var = np.diag(pred_cov_ret).clip(min=1e-16)
                        pred_std = np.sqrt(pred_var)
                        pred_corr_for_err = pred_cov_ret / np.outer(pred_std, pred_std)
                        np.fill_diagonal(pred_corr_for_err, 1.0)
                        pred_corr_for_err = np.clip(pred_corr_for_err, -1.0, 1.0)
                    else:
                        # Pure correlation models (no own variance head): build
                        # covariance from the external D_pred (vol_mode source).
                        # The joint PAT models are now output_type="covariance"
                        # and handled above with their OWN variance head.
                        _D = D_pred
                        pred_cov_ret = _D @ pred_raw @ _D
                        pred_corr_for_err = pred_raw

                    # Optional learned eigenvalue-shrinkage post-processing on the
                    # selected model's predicted covariance (eigenvectors fixed).
                    if eigen_shrinkage_model is not None and model_name == args.eigen_shrinkage_model:
                        _S = torch.tensor(pred_cov_ret, dtype=torch.float32, device=device)
                        with torch.no_grad():
                            pred_cov_ret = apply_eigen_shrinkage(_S, eigen_shrinkage_model).cpu().numpy()
                        # keep back-extracted correlation consistent with the cleaned covariance
                        _std = np.sqrt(np.diag(pred_cov_ret).clip(min=1e-16))
                        pred_corr_for_err = np.clip(pred_cov_ret / np.outer(_std, _std), -1.0, 1.0)
                        np.fill_diagonal(pred_corr_for_err, 1.0)

                    # Correlation-space errors (comparable across all models)
                    metrics[model_name]["frob_err"].append(get_frob_err(pred_corr_for_err, true_corr_mat))
                    metrics[model_name]["rmse_err"].append(get_rmse_err(pred_corr_for_err, true_corr_mat))
                    metrics[model_name]["mae_err"].append(get_mae_err(pred_corr_for_err, true_corr_mat))
                    # # Covariance-space errors (Frobenius + off-diagonal RMSE + MAE + QLIKE)
                    metrics[model_name]["cov_frob_err"].append(get_frob_err(pred_cov_ret, true_cov_ret))
                    metrics[model_name]["cov_rmse_err"].append(get_rmse_err(pred_cov_ret, true_cov_ret))
                    metrics[model_name]["cov_mae_err"].append(get_mae_err(pred_cov_ret, true_cov_ret))
                    # metrics[model_name]["cov_qlike"].append(get_qlike(pred_cov_ret, true_cov_ret))

                    # Save predictions for any model requested via --heatmap_models
                    if model_name in heatmap_model_set:
                        metrics[model_name]["predicted_covs"].append(pred_cov_ret)
                        metrics[model_name]["predicted_corrs"].append(pred_corr_for_err)

                    # Portfolio optimization with return-space covariance
                    w_model = get_min_variance_weights(pred_cov_ret, mode=args.weight_mode, max_leverage=args.max_leverage)
                    vars_res[model_name] = compute_portfolio_variance(w_model, true_cov_ret)
                    rets_res[model_name] = compute_portfolio_return(w_model, actual_return)
                    weights_res[model_name] = w_model
                except Exception as e:
                    logger.error(f"Error running inference for {model_name} on sample {sample_idx}: {e}")
                    continue

            # Advance stateful baselines (e.g. PrevDayHY) with the true correlation
            for model in models.values():
                if hasattr(model, "update"):
                    model.update(true_corr_mat)

            # Equal weight strategy
            w_eq = get_equal_weights(n_assets)
            vars_res["equal_weight"] = compute_portfolio_variance(w_eq, true_cov_ret)
            rets_res["equal_weight"] = compute_portfolio_return(w_eq, actual_return)
            weights_res["equal_weight"] = w_eq

            # Update metrics for all strategies
            for strategy in vars_res.keys():
                if strategy in metrics:
                    metrics[strategy]["vars"].append(vars_res[strategy])
                    metrics[strategy]["rets"].append(rets_res[strategy])
                    metrics[strategy]["weights"].append(weights_res[strategy])

            # Periodic partial checkpoint (atomic write).
            if _ckpt_interval > 0 and (sample_idx + 1) % _ckpt_interval == 0:
                _ckpt_dir.mkdir(parents=True, exist_ok=True)
                _ckpt_tmp = _ckpt_dir / f"backtest_partial_{_ckpt_key}_tmp.pkl"
                try:
                    with open(_ckpt_tmp, "wb") as _f:
                        pickle.dump({
                            "sample_idx":              sample_idx + 1,
                            "metrics":                 metrics,
                            "ground_truth_corrs_list": ground_truth_corrs_list,
                            "vol_pred_list":           vol_pred_list,
                            "vol_true_list":           vol_true_list,
                            "timing":                  timing,
                            "sample_timestamps":       sample_timestamps,
                            "online_returns_buffer":   online_returns_buffer,
                        }, _f, protocol=4)
                    _ckpt_tmp.replace(_ckpt_partial_path)
                    logger.info(f"Backtest checkpoint saved at sample {sample_idx + 1}.")
                except Exception as _exc:
                    logger.warning(f"Failed to save backtest checkpoint: {_exc}")

            sample_timestamps.append(pd.Timestamp(int(batch_t[i])))
            sample_idx += 1

    # Save complete backtest results so the next identical run skips the loop entirely.
    if not _backtest_complete and _ckpt_interval >= 0:
        _ckpt_dir.mkdir(parents=True, exist_ok=True)
        _ckpt_tmp = _ckpt_dir / f"backtest_complete_{_ckpt_key}_tmp.pkl"
        try:
            with open(_ckpt_tmp, "wb") as _f:
                pickle.dump({
                    "sample_idx":              sample_idx,
                    "metrics":                 metrics,
                    "ground_truth_corrs_list": ground_truth_corrs_list,
                    "vol_pred_list":           vol_pred_list,
                    "vol_true_list":           vol_true_list,
                    "timing":                  timing,
                    "sample_timestamps":       sample_timestamps,
                    "online_returns_buffer":   online_returns_buffer,
                }, _f, protocol=4)
            _ckpt_tmp.replace(_ckpt_complete_path)
            logger.info(f"Complete backtest results cached: {_ckpt_complete_path}")
            if _ckpt_partial_path.exists():
                _ckpt_partial_path.unlink()
        except Exception as _exc:
            logger.warning(f"Failed to save complete backtest cache: {_exc}")

    n_test_samples = sample_idx
    logger.info(f"Processed {n_test_samples} test samples.")

    # ── Inference Speed Table ─────────────────────────────────────────────────
    if timing:
        print("\n" + "=" * 90)
        print("INFERENCE SPEED — per-model latency (ms) over all test samples")
        print("=" * 90)
        print(
            f"{'Model':<32} | {'N':>6} | {'Mean':>8} | {'Median':>8} "
            f"| {'P95':>8} | {'Min':>8} | {'Max':>8} | {'Total(s)':>9}"
        )
        print("-" * 90)
        for mn, times in sorted(timing.items()):
            if not times:
                continue
            arr = np.array(times)
            print(
                f"{mn:<32} | {len(arr):>6} | {arr.mean():>8.2f} | "
                f"{np.median(arr):>8.2f} | {np.percentile(arr, 95):>8.2f} | "
                f"{arr.min():>8.2f} | {arr.max():>8.2f} | {arr.sum() / 1000:>9.3f}"
            )
        print("=" * 90)

    # Determine all strategies (ground truth, all models, equal weight)
    all_strategies = ["ground_truth"] + sorted(list(models.keys())) + ["equal_weight"]

    # ── Table 1: Portfolio metrics + covariance-space errors ─────────────────
    print("\n" + "=" * 190)
    print("BACKTEST RESULTS — Table 1: Portfolio Metrics & Covariance-Space Errors")
    print("=" * 190)
    print(
        f"{'Strategy':<24} | {'Mean Var':<12} | {'Std Var':<12} | {'CVaR5% Var':<12} "
        f"| {'Mean Return':<12} | {'Std Return':<12} | {'CVaR5% Ret':<12} "
        f"| {'Avg Cov Frob':<14} | {'Avg Cov RMSE':<14} | {'Avg Cov MAE':<14} "
        f"| {'Avg Cov QLIKE':<14} | {'Output Type':<12}"
    )
    print("-" * 190)

    for strategy in all_strategies:
        if strategy not in metrics:
            continue

        mean_var = np.nanmean(metrics[strategy]["vars"])
        mean_ret = np.nanmean(metrics[strategy]["rets"])
        std_var = np.nanstd(metrics[strategy]["vars"])
        std_ret = np.nanstd(metrics[strategy]["rets"])
        cvar_var = compute_cvar(metrics[strategy]["vars"], alpha=0.05, tail="right")
        cvar_ret = compute_cvar(metrics[strategy]["rets"], alpha=0.05, tail="left")

        frob_str = (
            f"{np.nanmean(metrics[strategy]['cov_frob_err']):.6f}"
            if metrics[strategy].get("cov_frob_err") else "N/A"
        )
        rmse_str = (
            f"{np.nanmean(metrics[strategy]['cov_rmse_err']):.6f}"
            if metrics[strategy].get("cov_rmse_err") else "N/A"
        )
        mae_str = (
            f"{np.nanmean(metrics[strategy]['cov_mae_err']):.6f}"
            if metrics[strategy].get("cov_mae_err") else "N/A"
        )
        qlike_str = (
            f"{np.nanmean(metrics[strategy]['cov_qlike']):.6f}"
            if metrics[strategy].get("cov_qlike") else "N/A"
        )

        model_obj = models.get(strategy)
        out_type = getattr(model_obj, "output_type", "correlation") if model_obj else "—"

        label = strategy
        if strategy == "OracleAvg":
            label = f"{strategy} (upper bound)"
        elif strategy in ("HistAvgHY", "HistAvgBasic"):
            label = f"{strategy} (legal baseline)"

        print(
            f"{label:<24} | {mean_var:<12.4e} | {std_var:<12.4e} | {cvar_var:<12.4e} "
            f"| {mean_ret:<12.4e} | {std_ret:<12.4e} | {cvar_ret:<12.4e} "
            f"| {frob_str:<14} | {rmse_str:<14} | {mae_str:<14} "
            f"| {qlike_str:<14} | {out_type:<12}"
        )

    print("=" * 190)

    # ── Table 2: Correlation-space errors ────────────────────────────────────
    print("\n" + "=" * 90)
    print("BACKTEST RESULTS — Table 2: Correlation-Space Errors")
    print("=" * 90)
    print(
        f"{'Strategy':<24} | {'Avg Frob Err':<14} | {'Avg RMSE Err (off-diag)':<24} "
        f"| {'Avg MAE Err':<14}"
    )
    print("-" * 90)

    for strategy in all_strategies:
        if strategy not in metrics or not metrics[strategy].get("frob_err"):
            continue

        frob_str = f"{np.nanmean(metrics[strategy]['frob_err']):.6f}"
        rmse_str = f"{np.nanmean(metrics[strategy]['rmse_err']):.6f}"
        mae_str = f"{np.nanmean(metrics[strategy]['mae_err']):.6f}"

        label = strategy
        if strategy == "OracleAvg":
            label = f"{strategy} (upper bound)"
        elif strategy in ("HistAvgHY", "HistAvgBasic"):
            label = f"{strategy} (legal baseline)"

        print(f"{label:<24} | {frob_str:<14} | {rmse_str:<24} | {mae_str:<14}")

    print("=" * 90)

    # ── Table 3: Variance Predictor Evaluation ───────────────────────────────
    vp = vt = None  # set inside if-block; used again after out_dir is defined
    if vol_pred_list:
        vp = np.stack(vol_pred_list)   # (N, n_assets)
        vt = np.stack(vol_true_list)   # (N, n_assets)
        per_asset_rmse = np.sqrt(np.mean((vp - vt) ** 2, axis=0))
        per_asset_mae  = np.mean(np.abs(vp - vt), axis=0)
        per_asset_pred_mean = vp.mean(axis=0)
        per_asset_true_mean = vt.mean(axis=0)

        print("\n" + "=" * 75)
        print("BACKTEST RESULTS — Table 3: Variance Predictor Evaluation")
        print(f"  vol_mode: {args.vol_mode} | N samples: {len(vol_pred_list)}")
        print("=" * 75)
        print(f"{'Asset':<22} | {'Vol RMSE':<12} | {'Vol MAE':<12} | {'Mean pred':<12} | {'Mean true':<12}")
        print("-" * 75)
        for j, asset_name in enumerate(available_assets):
            print(
                f"{asset_name:<22} | {per_asset_rmse[j]:<12.4e} | {per_asset_mae[j]:<12.4e} "
                f"| {per_asset_pred_mean[j]:<12.4e} | {per_asset_true_mean[j]:<12.4e}"
            )
        overall_rmse = np.sqrt(np.mean((vp - vt) ** 2))
        overall_mae  = np.mean(np.abs(vp - vt))
        print("-" * 75)
        print(
            f"{'ALL ASSETS (avg)':<22} | {overall_rmse:<12.4e} | {overall_mae:<12.4e} "
            f"| {vp.mean():<12.4e} | {vt.mean():<12.4e}"
        )
        print("=" * 75)

    out_dir = Path("data_metals")
    out_dir.mkdir(parents=True, exist_ok=True)

    active_model_keys = list(models.keys())
    plot_error_metrics(metrics, active_model_keys, out_dir, args)
    plot_returns_and_variance(metrics, active_model_keys, out_dir, args, n_test_samples, timestamps=sample_timestamps)
    plot_portfolio_weights(metrics, active_model_keys, out_dir, args, n_test_samples, available_assets, n_assets)
    plot_extra_analytics(metrics, active_model_keys, out_dir, args, n_test_samples)
    if vp is not None:
        plot_variance_diagnostics(vp, vt, available_assets, out_dir, args, timestamps=sample_timestamps)

    # ── Crisis-window analysis (e.g. nickel crisis, 2022-03) ──────────────────
    if getattr(args, "plot_crisis", True) and sample_timestamps:
        crisis_start_ts = pd.Timestamp(args.crisis_start)
        crisis_end_ts = pd.Timestamp(args.crisis_end)
        crisis_mask = np.array([
            crisis_start_ts <= ts <= crisis_end_ts for ts in sample_timestamps
        ])
        n_crisis = int(crisis_mask.sum())
        logger.info(
            f"Backtest samples span {sample_timestamps[0]} .. {sample_timestamps[-1]} "
            f"({len(sample_timestamps)} samples); crisis window "
            f"[{args.crisis_start}, {args.crisis_end}] -> {n_crisis} samples."
        )
        if n_crisis == 0:
            logger.warning(
                "Crisis window has 0 samples — try an earlier --test_start so the "
                "window_size lookback buffer fills before --crisis_start."
            )
        else:
            crisis_timestamps = [ts for ts, m in zip(sample_timestamps, crisis_mask) if m]
            crisis_out_dir = out_dir / "crisis_analysis"
            crisis_out_dir.mkdir(parents=True, exist_ok=True)

            metrics_crisis = {}
            for strategy, strat_metrics in metrics.items():
                sliced = dict(strat_metrics)
                for field, values in strat_metrics.items():
                    if isinstance(values, list) and len(values) == len(sample_timestamps):
                        sliced[field] = [v for v, m in zip(values, crisis_mask) if m]
                metrics_crisis[strategy] = sliced

            plot_returns_and_variance(
                metrics_crisis, active_model_keys, crisis_out_dir, args,
                n_test_samples=n_crisis, timestamps=crisis_timestamps,
            )

            if vp is not None and len(vp) == len(sample_timestamps):
                vp_crisis = vp[crisis_mask]
                vt_crisis = vt[crisis_mask]
                plot_variance_diagnostics(
                    vp_crisis, vt_crisis, available_assets, crisis_out_dir, args,
                    timestamps=crisis_timestamps,
                )

            # Full-period vs. crisis-window summary table
            print("\n" + "=" * 100)
            print(f"BACKTEST RESULTS — Crisis Window Summary [{args.crisis_start} .. {args.crisis_end}]")
            print("=" * 100)
            print(
                f"{'Strategy':<24} | {'Frob Err (full)':<16} | {'Frob Err (crisis)':<18} "
                f"| {'RMSE Err (full)':<16} | {'RMSE Err (crisis)':<18} "
                f"| {'QLIKE (full)':<14} | {'QLIKE (crisis)':<16} "
                f"| {'Var (full)':<14} | {'Var (crisis)':<14}"
            )
            print("-" * 100)
            for strategy in all_strategies:
                if strategy not in metrics:
                    continue
                full_m = metrics[strategy]
                crisis_m = metrics_crisis[strategy]

                def _fmt(d, key):
                    vals = d.get(key)
                    return f"{np.nanmean(vals):.6f}" if vals else "N/A"

                print(
                    f"{strategy:<24} | {_fmt(full_m, 'frob_err'):<16} | {_fmt(crisis_m, 'frob_err'):<18} "
                    f"| {_fmt(full_m, 'rmse_err'):<16} | {_fmt(crisis_m, 'rmse_err'):<18} "
                    f"| {_fmt(full_m, 'cov_qlike'):<14} | {_fmt(crisis_m, 'cov_qlike'):<16} "
                    f"| {_fmt(full_m, 'vars'):<14} | {_fmt(crisis_m, 'vars'):<14}"
                )
            print("=" * 100)

    for heatmap_key in heatmap_model_set:
        predicted_corrs = metrics.get(heatmap_key, {}).get("predicted_corrs", [])
        if not predicted_corrs:
            logger.warning(
                f"[{heatmap_key}] No predicted_corrs collected — skipping heatmap generation. "
                "Ensure the model is active (--use_* flag) and the name matches exactly."
            )
            continue

        hy_matrices = ground_truth_corrs_list
        if len(hy_matrices) != len(predicted_corrs):
            logger.error(
                f"[{heatmap_key}] Length mismatch: ground_truth={len(hy_matrices)}, "
                f"predictions={len(predicted_corrs)}"
            )
            continue

        safe_name = heatmap_key.replace(" ", "_")
        paired_heatmap_dir = out_dir / f"paired_heatmaps_{safe_name}"

        fake_timestamps = [f"Step_{i}" for i in range(len(predicted_corrs))]
        diagnose_prediction_dynamics(predicted_corrs)

        logger.info(f"[{heatmap_key}] Generating paired heatmaps → {paired_heatmap_dir}")
        image_paths = generate_paired_heatmaps(
            hy_matrices=hy_matrices,
            cov_matrices=predicted_corrs,
            timestamps=fake_timestamps,
            asset_names=available_assets,
            output_dir=str(paired_heatmap_dir),
            args=args,
        )
        if image_paths:
            gif_path = paired_heatmap_dir / "heatmap_animation.gif"
            generate_gif_from_images(image_paths, str(gif_path), fps=args.gif_fps)
            logger.info(f"[{heatmap_key}] GIF saved to {gif_path}")
    if args.plot_bar_charts:
        logger.info("Fetching raw price data to generate mid-price line charts for test set...")
        try:
            from artic_lake.data.reconstruction import reconstruct_outright_prices
            test_price_chunks = []
            for raw_chunk in tqdm(fetcher.iter_raw_data(
                start_date=args.test_start,
                end_date=args.test_end
            )):
                ref_time = pd.Timestamp(raw_chunk["time"].iloc[0])
                asset_map = resolve_asset_map(ref_time)
                price_df, _ = processor._raw_to_bars_and_ticks(raw_chunk, mixed_assets, asset_map=asset_map)
                if not price_df.empty:
                    clean_df = processor.clean_data(price_df, mixed_assets)
                    mid_prices = clean_df["mid_price"]
                    test_price_chunks.append(mid_prices)

            if test_price_chunks:
                mixed_test_prices = pd.concat(test_price_chunks)
                mixed_test_prices = mixed_test_prices[~mixed_test_prices.index.duplicated()].sort_index()
                mixed_arr = mixed_test_prices[mixed_assets].values
                outright_arr = reconstruct_outright_prices(mixed_arr, mixed_assets, outright_assets)
                full_test_prices = pd.DataFrame(outright_arr, index=mixed_test_prices.index, columns=outright_assets)
                logger.info(f"Full test prices shape: {full_test_prices.shape}, columns: {list(full_test_prices.columns)}")
                generate_price_line_charts(
                    df=full_test_prices,
                    targets=list(full_test_prices.columns),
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

    # ------------------------------------------------------------------
    # Optional: Mechanistic Interpretability Pass
    # ------------------------------------------------------------------
    if args.run_attention_analysis or args.run_ablation or args.run_grad_attribution:
        try:
            from artic_lake.interpretability import AttentionAnalyzer, AblationRunner, GradientAttributor
            interp_dir = out_dir / "interpretability"
            interp_dir.mkdir(exist_ok=True)
            gt_model = models.get("GraphTransformer")
            if gt_model is None:
                logger.warning("Interpretability requires GraphTransformer; skipping.")
            else:
                if args.run_attention_analysis:
                    AttentionAnalyzer().run_and_save(
                        gt_model, test_loader, available_assets, interp_dir,
                        n_samples=args.interp_n_samples,
                    )
                if args.run_ablation:
                    AblationRunner().run_and_save(
                        gt_model, test_loader, available_assets, interp_dir,
                        n_samples=args.interp_n_samples,
                    )
                if args.run_grad_attribution:
                    GradientAttributor().run_full_attribution(
                        gt_model, test_loader,
                        w=np.ones(n_assets) / n_assets,
                        asset_names=available_assets,
                        out_dir=interp_dir,
                        n_samples=args.interp_n_samples,
                    )
        except Exception as e:
            logger.error(f"Interpretability pass failed: {e}", exc_info=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arrow_path",
        type=str,
        default=BACKTEST_ARROW_PATH,
        help=(
            "Glob pattern or directory for Arrow data files. "
            "Pass a directory (e.g. dataset_2) to auto-expand to dataset_2/*.arrow. "
            f"Alternative dataset pattern: {DEFAULT_ARROW_PATH_2}"
        ),
    )
    parser.add_argument(
        "--test_arrow_path",
        type=str,
        default=BACKTEST_TEST_ARROW_PATH,
        help=(
            "Glob pattern or directory for the TEST dataloader's Arrow files. "
            "Set to a different folder than --arrow_path to source the test split "
            "from a separate dataset. Defaults to the train arrow path."
        ),
    )
    parser.add_argument("--bar_size", type=str, default=DEFAULT_BAR_SIZE_BACKTEST)
    parser.add_argument(
        "--n_levels",
        type=int,
        default=10,
        help="Number of order book levels to include as features (1=L1 only, 10=full book). "
             "n_features = 6 + 4*(n_levels-1) (ch0-2: return + L1 log-sizes; ch3-5: OFI, "
             "relative spread, micro-price deviation; per level: log-depth x2 + log-size x2).",
    )
    parser.add_argument("--train_start", type=str, default=BACKTEST_TRAIN_START)
    parser.add_argument("--train_end", type=str, default=BACKTEST_TRAIN_END)
    parser.add_argument("--test_start", type=str, default=BACKTEST_TEST_START)
    parser.add_argument("--test_end", type=str, default=BACKTEST_TEST_END)
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="(DEPRECATED) This parameter is kept for backward compatibility only and is not used. "
             "Use --use_* flags (e.g., --use_graph_transformer, --use_transformer, --use_ewma) instead.",
    )
    parser.add_argument("--n_metals", type=int, default=DEFAULT_N_METALS)
    parser.add_argument("--n_tenors", type=int, default=DEFAULT_N_TENORS)
    parser.add_argument("--window_size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--target_size", type=int, default=DEFAULT_TARGET_HORIZON)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE_BACKTEST)
    parser.add_argument(
        "--cache_dir",
        type=str,
        default='./.cache',
        help="Directory for the dataloader/HY/return-series .npz caches. "
             f"Use '{DEFAULT_CACHE_DIR}' to reuse the cache populated by train.py (default), "
             "or './.cache' for a backtest-local cache (the old default before this flag existed).",
    )
    # parser.add_argument(
    #     "--checkpoint_path",
    #     type=str,
    #     default="/rds/general/user/hq122/home/ArticLake_Covar/model_weights/GraphTransformer_20260420_205816_best_model.pt",
    #     help="Required path to the pre-trained model checkpoint.",
    # )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--crisis_start", type=str, default=NICKEL_CRISIS_START,
                         help="Start date of crisis sub-window for dedicated analysis/plots.")
    parser.add_argument("--crisis_end", type=str, default=NICKEL_CRISIS_END,
                         help="End date of crisis sub-window for dedicated analysis/plots.")
    parser.add_argument("--plot_crisis", action="store_true", default=False,
                         help="Generate crisis-window plots/summary if the test range overlaps [crisis_start, crisis_end].")
    parser.add_argument(
        "--n_splits", type=int, default=DEFAULT_N_SPLITS, help="Number of K-fold splits within the train window"
    )
    parser.add_argument(
        "--fold_idx",
        type=int,
        default=-1,
        help="Which fold to use as validation (-1 = last / most recent)",
    )
    parser.add_argument(
        "--heatmap_stride_minutes",
        type=int,
        default=1,
        help="Stride in minutes for HY correlation heatmap sliding window",
    )

    # =========================================================================
    # Neural Model Flags (NEW)
    # =========================================================================
    parser.add_argument(
        "--use_graph_transformer",
        action="store_true",
        default=DEFAULT_USE_GRAPH_TRANSFORMER,
        help="Enable GraphTransformer model",
    )
    parser.add_argument(
        "--use_graph_transformer_ablation",
        action="store_true",
        default=DEFAULT_USE_GRAPH_TRANSFORMER_ABALATION,
        help="Enable GraphTransformerAbalation model",
    )
    parser.add_argument(
        "--use_graph_transformer_ablation_average",
        action="store_true",
        default=DEFAULT_USE_GRAPH_TRANSFORMER_ABALATION_AVERAGE,
        help="Enable GraphTransformerAbalationAverage model",
    )
    parser.add_argument(
        "--use_graph_transformer_ablation_axial",
        action="store_true",
        default=DEFAULT_USE_GRAPH_TRANSFORMER_ABALATION_AXIAL,
        help="Enable GraphAblationTransformerAxial model",
    )
    parser.add_argument(
        "--use_graph_transformer_dual",
        action="store_true",
        default=DEFAULT_USE_GRAPH_TRANSFORMER_DUAL,
        help="Enable GraphTransformerDual model (dual-head: correlation + precision)",
    )
    parser.add_argument(
        "--checkpoint_graph_transformer_dual",
        type=str,
        default=DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_DUAL,
        help="Path to GraphTransformerDual checkpoint",
    )
    parser.add_argument(
        "--use_graph_transformer_joint",
        action="store_true",
        default=DEFAULT_USE_GRAPH_TRANSFORMER_JOINT,
        help="Enable GraphTransformerJoint model (joint correlation + variance head)",
    )
    parser.add_argument(
        "--checkpoint_graph_transformer_joint",
        type=str,
        default=DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_JOINT,
        help="Path to GraphTransformerJoint checkpoint",
    )
    parser.add_argument(
        "--use_graph_transformer_joint_ablation_average",
        action="store_true",
        default=DEFAULT_USE_GRAPH_TRANSFORMER_JOINT_ABLATION_AVERAGE,
        help="Enable GraphTransformerJointAblationAverage model (joint model with time-mean pooling instead of cross-lag attention)",
    )
    parser.add_argument(
        "--checkpoint_graph_transformer_joint_ablation_average",
        type=str,
        default=DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_JOINT_ABLATION_AVERAGE,
        help="Path to GraphTransformerJointAblationAverage checkpoint",
    )
    parser.add_argument(
        "--use_graph_transformer_joint_no_axial",
        action="store_true",
        default=DEFAULT_USE_GRAPH_TRANSFORMER_JOINT_NO_AXIAL,
        help="Enable GraphTransformerJointAblationNoAxial model (ablation: no axial transformers)",
    )
    parser.add_argument(
        "--checkpoint_graph_transformer_joint_no_axial",
        type=str,
        default=DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_JOINT_NO_AXIAL,
        help="Path to GraphTransformerJointAblationNoAxial checkpoint",
    )
    parser.add_argument(
        "--use_joint_variance_predictor",
        action="store_true",
        default=DEFAULT_USE_JOINT_VARIANCE_PREDICTOR,
        help="Load a GraphTransformerJoint checkpoint to supply D_pred vol (used with --vol_mode joint_variance_predictor)",
    )
    parser.add_argument(
        "--checkpoint_joint_variance_predictor",
        type=str,
        default=DEFAULT_CHECKPOINT_JOINT_VARIANCE_PREDICTOR,
        help="Path to GraphTransformerJoint checkpoint used as joint variance predictor",
    )
    parser.add_argument(
        "--use_graph_factor_transformer",
        action="store_true",
        default=DEFAULT_USE_GRAPH_FACTOR_TRANSFORMER,
        help="Enable GraphFactorTransformer model",
    )
    parser.add_argument(
        "--use_transformer",
        action="store_true",
        default=DEFAULT_USE_TRANSFORMER,
        help="Enable TimeSeriesTransformer model",
    )
    parser.add_argument(
        "--use_simple_nn",
        action="store_true",
        default=DEFAULT_USE_SIMPLE_NN,
        help="Enable SimpleNN model",
    )
    parser.add_argument(
        "--use_neural_cov",
        action="store_true",
        default=DEFAULT_USE_NEURAL_COV,
        help="Enable NeuralCovPredictor model",
    )

    # =========================================================================
    # Classical Baseline Flags (NEW)
    # =========================================================================
    parser.add_argument(
        "--use_ewma",
        action="store_true",
        default=DEFAULT_USE_EWMA,
        help="Enable EWMA baseline",
    )
    parser.add_argument(
        "--use_dcc_garch",
        action="store_true",
        default=DEFAULT_USE_DCC_GARCH,
        help="Enable DCC-GARCH baseline",
    )
    parser.add_argument(
        "--use_har_drd",
        action="store_true",
        default=DEFAULT_USE_HAR_DRD,
        help="Enable HAR-DRD baseline",
    )
    parser.add_argument(
        "--use_vhar",
        action="store_true",
        default=DEFAULT_USE_VHAR,
        help="Enable VHAR baseline",
    )
    parser.add_argument(
        "--use_mle",
        action="store_true",
        default=DEFAULT_USE_MLE,
        help="Enable MLE baseline",
    )
    parser.add_argument(
        "--use_ls",
        action="store_true",
        default=DEFAULT_USE_LS,
        help="Enable Ledoit-Wolf Linear Shrinkage baseline",
    )
    parser.add_argument(
        "--use_qis",
        action="store_true",
        default=DEFAULT_USE_QIS,
        help="Enable QIS (Non-linear Shrinkage) baseline",
    )
    parser.add_argument(
        "--use_hist_avg_hy",
        action="store_true",
        default=DEFAULT_USE_HIST_AVG_HY,
        help="Enable Historical Average (HY) baseline: mean of HY correlation targets from train set",
    )
    parser.add_argument(
        "--use_hist_avg_basic",
        action="store_true",
        default=DEFAULT_USE_HIST_AVG_BASIC,
        help="Enable Historical Average (Basic) baseline: sample covariance from training log-returns",
    )
    parser.add_argument(
        "--use_oracle_avg",
        action="store_true",
        default=DEFAULT_USE_ORACLE_AVG,
        help="Enable Oracle Average baseline (theoretical upper bound)",
    )
    parser.add_argument(
        "--use_prev_day_hy",
        action="store_true",
        default=DEFAULT_USE_PREV_DAY_HY,
        help="Enable PreviousDayHY baseline: lag-1 rolling HY estimator",
    )
    parser.add_argument(
        "--use_identity",
        action="store_true",
        default=DEFAULT_USE_IDENTITY,
        help="Enable Identity baseline: always predicts the identity correlation matrix",
    )

    # =========================================================================
    # Realized-Kernel (HY-style) Baseline Flags
    # =========================================================================
    parser.add_argument(
        "--use_har_drd_hy",
        action="store_true",
        default=DEFAULT_USE_HAR_DRD_HY,
        help="Enable HAR-DRD-HY baseline (HAR-DRD with Realized Kernel covariance)",
    )
    parser.add_argument(
        "--use_vhar_hy",
        action="store_true",
        default=DEFAULT_USE_VHAR_HY,
        help="Enable VHAR-HY baseline (VHAR with Realized Kernel covariance)",
    )
    parser.add_argument(
        "--use_dcc_garch_hy",
        action="store_true",
        default=DEFAULT_USE_DCC_GARCH_HY,
        help="Enable DCC-GARCH-HY baseline (DCC-GARCH with RK estimate of Q_bar)",
    )
    parser.add_argument(
        "--use_ewma_hy",
        action="store_true",
        default=DEFAULT_USE_EWMA_HY,
        help="Enable EWMA-HY baseline (EWMA-weighted Realized Kernel covariance)",
    )
    parser.add_argument(
        "--use_mle_hy",
        action="store_true",
        default=DEFAULT_USE_MLE_HY,
        help="Enable MLE-HY baseline (sample correlation replaced by Realized Kernel)",
    )
    parser.add_argument(
        "--use_ls_hy",
        action="store_true",
        default=DEFAULT_USE_LS_HY,
        help="Enable LS-HY baseline (Ledoit-Wolf shrinkage on Realized Kernel covariance)",
    )
    parser.add_argument(
        "--use_qis_hy",
        action="store_true",
        default=DEFAULT_USE_QIS_HY,
        help="Enable QIS-HY baseline (RMT eigenvalue clipping on Realized Kernel covariance)",
    )

    # =========================================================================
    # HAR-Q / Semi-HAR Family Flags
    # =========================================================================
    parser.add_argument(
        "--use_vharq",
        action="store_true",
        default=DEFAULT_USE_VHARQ,
        help="Enable VHARQ baseline (VHAR + per-pair quarticity adjustment, Bollerslev et al. 2018)",
    )
    parser.add_argument(
        "--use_harq_drd",
        action="store_true",
        default=DEFAULT_USE_HARQ_DRD,
        help="Enable HARQ-DRD baseline (HAR-DRD + global quarticity scalar, Bollerslev et al. 2018)",
    )
    parser.add_argument(
        "--use_semi_har",
        action="store_true",
        default=DEFAULT_USE_SEMI_HAR,
        help="Enable Semi-HAR baseline (global OLS on semi-covariance decomposition, Bollerslev et al. 2020)",
    )
    parser.add_argument(
        "--use_semi_vhar",
        action="store_true",
        default=DEFAULT_USE_SEMI_VHAR,
        help="Enable Semi-VHAR baseline (per-pair element-wise semi-covariance HAR)",
    )
    parser.add_argument(
        "--use_mheavy",
        action="store_true",
        default=DEFAULT_USE_MHEAVY,
        help="Enable simplified MHEAVY baseline (HAR-RV variance + VHAR correlation, Noureldin et al. 2012)",
    )
    parser.add_argument(
        "--use_chol_mf",
        action="store_true",
        default=DEFAULT_USE_CHOL_MF,
        help="Enable CholMF baseline (Cholesky-PCA factor HAR model)",
    )
    parser.add_argument(
        "--use_har_drd_mf",
        action="store_true",
        default=DEFAULT_USE_HAR_DRD_MF,
        help="Enable HAR-DRD-MF baseline (semi-cov HAR-DRD + Cholesky matrix factor)",
    )

    # =========================================================================
    # Checkpoint Paths (NEW)
    # =========================================================================
    parser.add_argument(
        "--checkpoint_graph_transformer",
        type=str,
        default=DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER,
        help="Path to GraphTransformer checkpoint",
    )
    parser.add_argument(
        "--checkpoint_graph_factor_transformer",
        type=str,
        default=DEFAULT_CHECKPOINT_GRAPH_FACTOR_TRANSFORMER,
        help="Path to GraphFactorTransformer checkpoint",
    )
    parser.add_argument(
        "--checkpoint_graph_transformer_ablation",
        type=str,
        default=DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_ABLATION,
        help="Path to GraphTransformerAbalation checkpoint",
    )
    parser.add_argument(
        "--checkpoint_graph_transformer_ablation_average",
        type=str,
        default=DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_ABLATION_AVERAGE,
        help="Path to GraphTransformerAbalationAverage checkpoint",
    )
    parser.add_argument(
        "--checkpoint_graph_transformer_ablation_axial",
        type=str,
        default=DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_ABLATION_AXIAL,
        help="Path to GraphAblationTransformerAxial checkpoint",
    )
    parser.add_argument(
        "--checkpoint_transformer",
        type=str,
        default=DEFAULT_CHECKPOINT_TRANSFORMER,
        help="Path to Transformer checkpoint",
    )
    parser.add_argument(
        "--checkpoint_simple_nn",
        type=str,
        default=DEFAULT_CHECKPOINT_SIMPLE_NN,
        help="Path to SimpleNN checkpoint",
    )
    parser.add_argument(
        "--checkpoint_neural_cov",
        type=str,
        default=DEFAULT_CHECKPOINT_NEURAL_COV,
        help="Path to NeuralCov checkpoint",
    )
    parser.add_argument(
        "--vol_mode",
        type=str,
        default=DEFAULT_VOL_MODE,
        choices=["historical", "oracle", "variance_predictor", "joint_variance_predictor"],
        help=(
            "Volatility estimation method for D_pred (portfolio optimization input). "
            "'historical': std of returns in input window — no oracle (default). "
            "'oracle': true realized vol from target period — upper-bound reference. "
            "'variance_predictor': use trained VariancePredictor (requires --use_variance_predictor). "
            "'joint_variance_predictor': use GraphTransformerJoint vol head (requires --use_joint_variance_predictor)."
        ),
    )
    parser.add_argument(
        "--use_variance_predictor",
        action="store_true",
        default=DEFAULT_USE_VARIANCE_PREDICTOR,
        help="Load a trained VariancePredictor checkpoint (used when --vol_mode variance_predictor)",
    )
    parser.add_argument(
        "--use_eigen_shrinkage",
        action="store_true",
        default=DEFAULT_USE_EIGEN_SHRINKAGE,
        help="Apply learned eigenvalue shrinkage as post-processing on one model's predicted covariance.",
    )
    parser.add_argument(
        "--checkpoint_eigen_shrinkage",
        type=str,
        default=DEFAULT_CHECKPOINT_EIGEN_SHRINKAGE,
        help="Path to a trained EigenShrinkageNet checkpoint.",
    )
    parser.add_argument(
        "--eigen_shrinkage_model",
        type=str,
        default="PairwiseAxialTransformers",
        help="Name (models-dict key) of the model whose predicted covariance gets eigen-shrinkage post-processing.",
    )
    parser.add_argument(
        "--weight_mode",
        type=str,
        default=DEFAULT_WEIGHT_MODE,
        choices=["long_only", "short_only", "long_short", "unlimited"],
        help=(
            "Portfolio weight constraint mode for GMV optimization. "
            "'long_only': bounds [0,1], sum=1 (default). "
            "'short_only': bounds [-1,0], sum=-1 (fully short). "
            "'long_short': bounds [-L,L], sum=1, gross exposure ≤ L (use --max_leverage). "
            "'unlimited': analytical GMV w ∝ Σ⁻¹1, no bounds."
        ),
    )
    parser.add_argument(
        "--max_leverage",
        type=float,
        default=DEFAULT_MAX_LEVERAGE,
        help="Maximum gross leverage (sum of |w|) for --weight_mode long_short",
    )
    parser.add_argument(
        "--checkpoint_variance_predictor",
        type=str,
        default=DEFAULT_CHECKPOINT_VARIANCE_PREDICTOR,
        help="Path to VariancePredictor checkpoint (.pt file)",
    )

    # =========================================================================
    # Classical Model Hyperparameters (NEW)
    # =========================================================================
    parser.add_argument(
        "--har_short_win",
        type=int,
        default=DEFAULT_HAR_SHORT_WIN,
        help="HAR short window size",
    )
    parser.add_argument(
        "--har_med_win",
        type=int,
        default=DEFAULT_HAR_MED_WIN,
        help="HAR medium window size",
    )
    parser.add_argument(
        "--har_long_win",
        type=int,
        default=DEFAULT_HAR_LONG_WIN,
        help="HAR long window size",
    )
    parser.add_argument(
        "--vhar_short_win",
        type=int,
        default=DEFAULT_VHAR_SHORT_WIN,
        help="VHAR short window size",
    )
    parser.add_argument(
        "--vhar_med_win",
        type=int,
        default=DEFAULT_VHAR_MED_WIN,
        help="VHAR medium window size",
    )
    parser.add_argument(
        "--vhar_long_win",
        type=int,
        default=DEFAULT_VHAR_LONG_WIN,
        help="VHAR long window size",
    )
    parser.add_argument(
        "--ewma_alpha",
        type=float,
        default=DEFAULT_EWMA_ALPHA,
        help="EWMA smoothing parameter",
    )
    parser.add_argument(
        "--enable_online_refit",
        action="store_true",
        default=False,
        help=(
            "Master switch for online re-fitting of statistical models (HAR-DRD, VHAR, DCC-GARCH) "
            "during the test loop. Must also set --online_refit_interval / --dcc_refit_interval > 0. "
            "Disabled by default; pass this flag to turn on expanding-window re-fitting."
        ),
    )
    parser.add_argument(
        "--online_refit_interval",
        type=int,
        default=0,
        help=(
            "If > 0 and --enable_online_refit is set, re-fit HAR-DRD and VHAR (and HY variants) "
            "every N test steps using an expanding window of train + seen test returns. "
            "Typical: 1 (every step, cheap)."
        ),
    )
    parser.add_argument(
        "--dcc_refit_interval",
        type=int,
        default=0,
        help=(
            "If > 0 and --enable_online_refit is set, re-fit DCC-GARCH (and HY variant) "
            "every N test steps using an expanding window of train + seen test returns. "
            "Typical: 50 (expensive GARCH optimization)."
        ),
    )

    # Plot control arguments
    parser.add_argument(
        "--no_cache_train_returns",
        action="store_true",
        default=False,
        help="Force recompute training returns even if a cache file exists.",
    )
    parser.add_argument(
        "--plot_bar_charts",
        action="store_true",
        default=False,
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
        "--plot_variance_diagnostics",
        action="store_true",
        default=True,
        help=(
            "Generate variance predictor diagnostic plots when --vol_mode is "
            "variance_predictor or joint_variance_predictor. Produces: "
            "variance_timeseries.png, variance_scatter.png, variance_bias_analysis.png."
        ),
    )

    parser.add_argument(
        "--heatmap_models",
        type=str,
        nargs="*",
        default=DEFAULT_HEATMAP_MODEL,
        metavar="MODEL",
        help=(
            "Models to generate paired heatmaps and GIF for (space-separated). "
            "Each model saves to data_metals/paired_heatmaps_{model_name}/. "
            "Valid names match the active --use_* model keys, e.g.: "
            "GraphTransformerAbalation GraphTransformer DCC-GARCH LS EWMA HistAvg OracleAvg HAR-DRD VHAR MLE"
        ),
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
        default=20,
        help="Number of steps before and after most active window to show",
    )
    parser.add_argument(
        "--heatmap_font_scale",
        type=float,
        default=1.0,
        help="Font scale factor for heatmap text (adjusts based on number of assets)",
    )
    parser.add_argument(
        "--gif_fps",
        type=int,
        default=2,
        help="Frames per second for the animated GIF of paired heatmaps",
    )

    # =========================================================================
    # Mechanistic Interpretability Flags
    # =========================================================================
    parser.add_argument(
        "--run_attention_analysis",
        action="store_true",
        default=False,
        help="Run attention lag analyzer (Module 1) after backtest",
    )
    parser.add_argument(
        "--run_ablation",
        action="store_true",
        default=False,
        help="Run spike ablation study (Module 2) after backtest",
    )
    parser.add_argument(
        "--run_grad_attribution",
        action="store_true",
        default=False,
        help="Run Cholesky gradient attribution (Module 4) after backtest",
    )
    parser.add_argument(
        "--interp_n_samples",
        type=int,
        default=200,
        help="Number of test batches to use for each interpretability module",
    )

    # =========================================================================
    # Backtest Checkpointing
    # =========================================================================
    parser.add_argument(
        "--backtest_checkpoint_interval",
        type=int,
        default=-1,
        help=(
            "Save a partial backtest checkpoint every N completed samples so an interrupted "
            "run can resume without restarting from scratch. "
            "0 = only save a final complete cache at the end; -1 = disable all checkpointing (default: "
            "results are always recomputed so model/weight changes are never masked by stale caches)."
        ),
    )

    args = parser.parse_args()
    main(args)
