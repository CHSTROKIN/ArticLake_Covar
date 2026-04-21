# Data Defaults
DEFAULT_ASSETS = ["Copper (Cu)", "Aluminum (Al)", "Nickel (Ni)", "Lead (Pb)", "Zinc (Zn)"]
DEFAULT_ARROW_PATH = "dataset/*.arrow"
DEFAULT_BAR_SIZE_TRAIN = "1s"
DEFAULT_BAR_SIZE_BACKTEST = "1s"
DEFAULT_K_MINUTES = 5
DEFAULT_OUTPUT_DIR = "data_metals"
DEFAULT_CHUNK_ROWS = 10_000_000


# Training Date Defaults
TRAIN_START = "2025-01-01"
TRAIN_END = "2025-09-01"

TRAIN_TEST_START = "2025-09-02"
TRAIN_TEST_END = "2025-09-22"

# Backtest Date Defaults
BACKTEST_TRAIN_START = "2025-8-01"
BACKTEST_TRAIN_END = "2025-8-10"
BACKTEST_TEST_START = "2025-9-02"
BACKTEST_TEST_END = "2025-9-22"

# Model Defaults
DEFAULT_MODEL = "GraphTransformer"
DEFAULT_N_METALS = 5
DEFAULT_N_TENORS = 3
DEFAULT_N_SPLITS = 10

# Hyperparameters
DEFAULT_WINDOW_SIZE = 3600 * 8 
DEFAULT_STRIDE = 1600
DEFAULT_BATCH_SIZE_TRAIN = 1
DEFAULT_BATCH_SIZE_BACKTEST = 1
DEFAULT_EPOCHS = 60
DEFAULT_LR = 1e-3
DEFAULT_SEED = 42
DEFAULT_TARGET_HORIZON = 3600


# Paths
DEFAULT_CHECKPOINT_DIR = "model_weights"
DEFAULT_CACHE_DIR = "/rds/general/user/hq122/ephemeral/cache"

# =========================================================================
# Backtest: Neural Model Flags (GraphTransformer default True, others False)
# =========================================================================
DEFAULT_USE_GRAPH_TRANSFORMER = True
DEFAULT_USE_TRANSFORMER = False
DEFAULT_USE_SIMPLE_NN = False
DEFAULT_USE_NEURAL_COV = False

# =========================================================================
# Backtest: Classical Baseline Flags (all default False)
# =========================================================================
DEFAULT_USE_EWMA = False
DEFAULT_USE_DCC_GARCH = False
DEFAULT_USE_HAR_DRD = False
DEFAULT_USE_VHAR = False
DEFAULT_USE_MLE = False
DEFAULT_USE_LS = False
DEFAULT_USE_QIS = False
DEFAULT_USE_HIST_AVG = False
DEFAULT_USE_ORACLE_AVG = False

# =========================================================================
# Backtest: Neural Model Checkpoint Paths
# =========================================================================
DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER = "model_weights/graph_transformer.pt"
DEFAULT_CHECKPOINT_TRANSFORMER = "model_weights/transformer.pt"
DEFAULT_CHECKPOINT_SIMPLE_NN = "model_weights/simple_nn.pt"
DEFAULT_CHECKPOINT_NEURAL_COV = "model_weights/neural_cov.pt"

# =========================================================================
# Backtest: Classical Model Hyperparameters
# =========================================================================
DEFAULT_HAR_SHORT_WIN = 128
DEFAULT_HAR_MED_WIN = 512
DEFAULT_HAR_LONG_WIN = 1024

DEFAULT_VHAR_SHORT_WIN = 128
DEFAULT_VHAR_MED_WIN = 512
DEFAULT_VHAR_LONG_WIN = 1024

DEFAULT_EWMA_ALPHA = 0.94

