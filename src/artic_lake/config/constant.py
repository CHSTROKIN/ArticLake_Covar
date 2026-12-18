"""Experiment defaults for training, backtesting and Colab.

Paths are relative to the working directory. Explicit CLI arguments win.
Keep the immutable data conventions below the experiment settings.
"""

# Data Defaults
DEFAULT_ARROW_PATH = "dataset/*.arrow"
DEFAULT_ARROW_PATH_2 = "dataset_2/*.arrow"
DEFAULT_BAR_SIZE_TRAIN = "5min"
DEFAULT_BAR_SIZE_BACKTEST = DEFAULT_BAR_SIZE_TRAIN
DEFAULT_OUTPUT_DIR = "data_metals"
DEFAULT_CHUNK_ROWS = 10_000_000
DEFAULT_N_LEVEL = 10

# Training Date Defaults
TRAIN_START = "2025-03-29"
TRAIN_END = "2025-12-01"

TRAIN_TEST_START = "2025-12-02"
TRAIN_TEST_END = "2026-03-01"

# Backtest Date Defaults

BACKTEST_TRAIN_START = "2025-09-01"
BACKTEST_TRAIN_END = TRAIN_END
BACKTEST_TEST_START = TRAIN_TEST_START
BACKTEST_TEST_END = TRAIN_TEST_END

# Model Defaults
DEFAULT_MODEL = "GraphTransformerJoint"
DEFAULT_HEATMAP_MODEL = []
DEFAULT_N_METALS = 5
DEFAULT_N_TENORS = 4
DEFAULT_N_SPLITS = 10

# Hyperparameters
DEFAULT_WINDOW_SIZE = 2040
DEFAULT_STRIDE = 102
DEFAULT_BATCH_SIZE_TRAIN = 8
DEFAULT_BATCH_SIZE_BACKTEST = DEFAULT_BATCH_SIZE_TRAIN
DEFAULT_EPOCHS = 256
DEFAULT_LR = 1e-3
DEFAULT_SEED = 256
DEFAULT_TARGET_HORIZON = 102

DEFAULT_FOLD_IDX = -1
DEFAULT_WANDB = False
DEFAULT_PLOT = True
DEFAULT_GRAPH_WIDTH = 64
DEFAULT_SMALL_WIDTH = 32
DEFAULT_HEADS = 4
DEFAULT_MAX_LAG = 60
DEFAULT_FACTOR_RANK = 4
DEFAULT_TRANSFORMER_LAYERS = 2
DEFAULT_HIDDEN_DIM = 128
DEFAULT_ENCODER_DIM = 64

# Paths
DEFAULT_CHECKPOINT_DIR = "model_weights"
DEFAULT_CACHE_DIR = ".cache"
DEFAULT_SAE_CHECKPOINT_DIR = f"{DEFAULT_CHECKPOINT_DIR}/sae/sae_expansion32_l10.001.pt"

# Backtest: Neural Model Flags
DEFAULT_USE_GRAPH_TRANSFORMER = False
DEFAULT_USE_GRAPH_TRANSFORMER_ABALATION = False
DEFAULT_USE_GRAPH_TRANSFORMER_ABALATION_AVERAGE = True
DEFAULT_USE_GRAPH_TRANSFORMER_ABALATION_AXIAL = False
DEFAULT_USE_GRAPH_FACTOR_TRANSFORMER = False
DEFAULT_USE_GRAPH_TRANSFORMER_DUAL = False
DEFAULT_USE_TRANSFORMER = True
DEFAULT_USE_SIMPLE_NN = False
DEFAULT_USE_NEURAL_COV = False
DEFAULT_VOL_MODE = "historical" #joint_variance_predictor, variance_predictor, oracle, historical

# Backtest: Classical Baseline Flags
DEFAULT_USE_EWMA = True
DEFAULT_USE_DCC_GARCH = True
DEFAULT_USE_HAR_DRD = True
DEFAULT_USE_VHAR = True
DEFAULT_USE_MLE = True
DEFAULT_USE_LS = True
DEFAULT_USE_QIS = True
DEFAULT_USE_HIST_AVG_HY = True
DEFAULT_USE_HIST_AVG_BASIC = True
DEFAULT_USE_ORACLE_AVG = False
DEFAULT_USE_PREV_DAY_HY = False
DEFAULT_USE_IDENTITY = False

# Backtest: Realized-Kernel (HY-style) Baseline Flags
DEFAULT_USE_HAR_DRD_HY = False
DEFAULT_USE_VHAR_HY = False
DEFAULT_USE_DCC_GARCH_HY = False
DEFAULT_USE_EWMA_HY = False
DEFAULT_USE_MLE_HY = False
DEFAULT_USE_LS_HY = False
DEFAULT_USE_QIS_HY = False

# Backtest: Neural Model Checkpoint Paths
DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER = f"{DEFAULT_CHECKPOINT_DIR}/GraphTransformer_w2040_t102_s102_bar5min_m5t4_GMVPortfoliox1.0+FisherZHuberx1.0+EigenvalueBarrierx10.0_20260528_203804_last.pt"
DEFAULT_CHECKPOINT_GRAPH_FACTOR_TRANSFORMER = f"{DEFAULT_CHECKPOINT_DIR}/GraphFactorTransformer_w2040_t102_s102_bar5min_m5t10_Steinx1.0+GMVPortfoliox1.0+EigenvalueBarrierx0.1_20260503_015510_best.pt"
DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_ABLATION = ""
DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_ABLATION_AVERAGE = f"{DEFAULT_CHECKPOINT_DIR}/GraphTransformerAbalationAverage_w2040_t102_s102_bar5min_m5t4_GMVPortfoliox1.0+FisherZHuberx1.0+EigenvalueBarrierx10.0_20260530_134612_last.pt"
DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_ABLATION_AXIAL = f"{DEFAULT_CHECKPOINT_DIR}/GraphAblationTransformerAxial_w2040_t102_s102_bar5min_m5t10_GMVPortfoliox2.0+EigenvalueBarrierx0.25+WeightedOffDiagonalx1.0_20260504_135219_best.pt"
DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_DUAL = f"{DEFAULT_CHECKPOINT_DIR}/GraphTransformerDual_w2040_t102_s102_bar5min_m5t10_GMVPortfoliox1.0+FisherZHuberx2.0+EigenvalueBarrierx1.0+DualMatrixx1.0_20260515_212808_last.pt"
DEFAULT_CHECKPOINT_TRANSFORMER = f"{DEFAULT_CHECKPOINT_DIR}/transformer.pt"
DEFAULT_CHECKPOINT_SIMPLE_NN = f"{DEFAULT_CHECKPOINT_DIR}/simple_nn.pt"
DEFAULT_CHECKPOINT_NEURAL_COV = f"{DEFAULT_CHECKPOINT_DIR}/neural_cov.pt"

# Backtest: Classical Model Hyperparameters
DEFAULT_HAR_SHORT_WIN = 102
DEFAULT_HAR_MED_WIN = 510
DEFAULT_HAR_LONG_WIN = 2040

DEFAULT_VHAR_SHORT_WIN = 102
DEFAULT_VHAR_MED_WIN = 510
DEFAULT_VHAR_LONG_WIN = 2040

DEFAULT_EWMA_ALPHA = 0.94

# Backtest: Variance Predictor
DEFAULT_USE_VARIANCE_PREDICTOR = True
DEFAULT_CHECKPOINT_VARIANCE_PREDICTOR = f"{DEFAULT_CHECKPOINT_DIR}/VariancePredictor_w2040_t102_s102_bar5min_m5t4_None_20260530_135012_best.pt"

# Backtest: learned eigenvalue shrinkage (post-processing on predicted cov)
DEFAULT_USE_EIGEN_SHRINKAGE = False
DEFAULT_CHECKPOINT_EIGEN_SHRINKAGE = f"{DEFAULT_CHECKPOINT_DIR}/eigen_shrinkage_mlp.pt"

# Backtest: GraphTransformerJoint (joint correlation + variance model)
DEFAULT_USE_GRAPH_TRANSFORMER_JOINT = True
DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_JOINT = f"{DEFAULT_CHECKPOINT_DIR}/GraphTransformerJoint_w2040_t102_s102_bar5min_m5t4_FullCovGMVx50.0+FisherZHuberx10.0+EigenvalueBarrierx10.0+VolQLikex1.0+LogHuberLossx1.0_20260530_234216_best.pt"
DEFAULT_USE_GRAPH_TRANSFORMER_JOINT_ABLATION_AVERAGE = False
DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_JOINT_ABLATION_AVERAGE = f"{DEFAULT_CHECKPOINT_DIR}/GraphTransformerJointAblationAverage_w2040_t102_s102_bar5min_m5t10_FullCovGMVx1.0+FisherZHuberx2.0+EigenvalueBarrierx1.0+VolLogMSEx1.0_20260523_024458_best.pt"

# Joint Variance Predictor: uses GraphTransformerJoint's vol head as D_pred source
DEFAULT_USE_JOINT_VARIANCE_PREDICTOR = True
DEFAULT_CHECKPOINT_JOINT_VARIANCE_PREDICTOR = DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_JOINT

# Backtest: Portfolio Weight Mode
DEFAULT_WEIGHT_MODE = "long_only" # "long_only", "short_only", "long_short", "unlimited"
DEFAULT_MAX_LEVERAGE = 5.0

# Optional backtest models stay disabled until explicitly requested.
BACKTEST_ARROW_PATH = DEFAULT_ARROW_PATH
DEFAULT_USE_GRAPH_TRANSFORMER_JOINT_NO_AXIAL = False
DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_JOINT_NO_AXIAL = ""
DEFAULT_USE_VHARQ = False
DEFAULT_USE_HARQ_DRD = False
DEFAULT_USE_SEMI_HAR = False
DEFAULT_USE_SEMI_VHAR = False
DEFAULT_USE_MHEAVY = False
DEFAULT_USE_CHOL_MF = False
DEFAULT_USE_HAR_DRD_MF = False

# Train
DEFAULT_DATASET = "arrow"
DEFAULT_NO_CACHE = False
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_PATIENCE = 10
DEFAULT_LOSS_EPS = 1e-3
DEFAULT_LOSS_DELTA = 1.0
DEFAULT_LOSS_THRESHOLD = 0.5
DEFAULT_ACTIVE_WEIGHT = 10.0
DEFAULT_BASE_WEIGHT = 1.0
DEFAULT_LOSSES = ["FullCovGMV", "FisherZHuber", "EigenvalueBarrier", "VolQLike", "LogHuberLoss"]
DEFAULT_LOSS_WEIGHTS = [50.0, 10.0, 10.0, 1.0, 5.0]
DEFAULT_RECON_WEIGHT = 1.0
DEFAULT_GMV_EPS = 1e-4
DEFAULT_NO_SCALE_BY_N = False
DEFAULT_EIGEN_BARRIER_TAU = 0.3
DEFAULT_DUAL_LAMBDA_SPARSE = 1e-3
DEFAULT_DUAL_BETA_CONSIST = 1.0
DEFAULT_PRECISION_L1 = 0.0

# Train variance
DEFAULT_VARIANCE_D_MODEL = 8
DEFAULT_VARIANCE_LOSSES = ["QLike", "LogHuber"]
DEFAULT_VARIANCE_LOSS_WEIGHTS = [1.0, 0.3]
DEFAULT_VARIANCE_WEIGHT_DECAY = 1e-3
DEFAULT_VARIANCE_PATIENCE = 30

# Backtest portfolio
DEFAULT_BACKTEST_EPOCHS = 10
DEFAULT_HEATMAP_STRIDE_MINUTES = 1
DEFAULT_EIGEN_SHRINKAGE_MODEL = "PairwiseAxialTransformers"
DEFAULT_STAT_BACKEND = "r"
DEFAULT_MCS_SIZE = 0.10
DEFAULT_BOOTSTRAP_REPS = 1000
DEFAULT_STAT_OUT_DIR = f"{DEFAULT_OUTPUT_DIR}/benchmark_stats"
DEFAULT_ENABLE_ONLINE_REFIT = False
DEFAULT_ONLINE_REFIT_INTERVAL = 0
DEFAULT_DCC_REFIT_INTERVAL = 0
DEFAULT_NO_CACHE_TRAIN_RETURNS = False
DEFAULT_PLOT_BAR_CHARTS = False
DEFAULT_PLOT_ERRORS = True
DEFAULT_PLOT_RETURNS = True
DEFAULT_PLOT_WEIGHTS = True
DEFAULT_PLOT_ANALYTICS = True
DEFAULT_PLOT_VARIANCE_DIAGNOSTICS = True
DEFAULT_HEATMAP_MODE = "active_window"
DEFAULT_ACTIVE_WINDOW_K = 20
DEFAULT_HEATMAP_FONT_SCALE = 1.0
DEFAULT_GIF_FPS = 2
DEFAULT_RUN_ATTENTION_ANALYSIS = False
DEFAULT_RUN_ABLATION = False
DEFAULT_RUN_GRAD_ATTRIBUTION = False
DEFAULT_INTERP_N_SAMPLES = 200

# Backtest variance
DEFAULT_VARIANCE_OUT_DIR = f"{DEFAULT_OUTPUT_DIR}/variance_backtest"

# Data conventions. Changing scales requires rebuilding cached windows.
# (symbol_code, human_name, contract_prefix)
METALS = [
    ("AH", "Aluminum (Al)", "AHD"),
    ("CA", "Copper (Cu)",   "CAD"),
    ("PB", "Lead (Pb)",     "PBD"),
    ("NI", "Nickel (Ni)",   "NID"),
    ("ZS", "Zinc (Zn)",     "ZSD"),
]

CONSTANT_SUFFIXES = ["C", "3M"]

# Rollover thresholds: (month, day) on/after which we step to year+1
MAR_ROLL = (2, 1)   # Feb 1 → switch to next year's March contract
DEC_ROLL = (11, 1)  # Nov 1 → switch to next year's December contract


SYMBOL_MAP = {symbol: name for symbol, name, _ in METALS}
METAL_TO_PREFIX = {name: prefix for _, name, prefix in METALS}

# Earliest timestamp considered valid when filtering raw Arrow data. Rows
# with timestamps before this date are treated as corrupted/sentinel values.
MIN_VALID_TIME = "2020-01-01"

# Feature normalisation constants.
# With bps-scaled percentage returns, values are O(0.01-100), so no
# massive rescaling is needed (1.0 = no-op).
FEATURE_RETURN_SCALE: float = 1.0
FEATURE_SIZE_SCALE: float = 10.0
CH0_INPUT_SCALE = FEATURE_RETURN_SCALE * 100
# Basis-point scaling factor: percentage returns are multiplied by this
# to avoid numerical underflow in neural networks and HY estimation.
#   R_bps = (P_t - P_{t-1}) / P_{t-1} * 10000
# Correlation matrix is invariant to constant scaling; covariance is
# recovered as  Sigma_true = Sigma_pred / RETURN_BPS_SCALE^2.
RETURN_BPS_SCALE: float = 10000.0

# Dimensionless microstructure feature normalisation (divisors applied in
# DataProcessor.process_data). Chosen so each channel lands ~O(0.1-1),
# comparable to the return channel; relative-spread / micro-deviation /
# log-depth are raw dimensionless ratios (sub-bps, ~1e-4..1e-3), so their
# divisors are small to amplify them onto the same scale. Calibrate against
# scripts/inspect_features.py before a full retrain. OFI is naturally in
# [-1, 1] and is fed unscaled.
# Calibrated against scripts/inspect_features.py (dataset/*.arrow, 2025-09-01..04,
# 5min bars) so each channel's |p99| lands ~O(1), comparable to ch0/log-sizes.
FEATURE_SPREAD_SCALE: float = 3e-2   # relative bid-ask spread:  (ask-bid)/denom
FEATURE_MICRO_SCALE: float = 1.2e-2  # micro-price log deviation: Λ(micro)-Λ(mid)
FEATURE_DEPTH_SCALE: float = 1e-2    # multi-level log depth:     Λ(best)-Λ(level_k)
