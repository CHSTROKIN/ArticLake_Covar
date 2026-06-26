# Data Defaults
DEFAULT_ARROW_PATH = "/rds/general/user/hq122/ephemeral/dataset_4/*.arrow" #/rds/general/user/hq122/ephemeral/dataset_3/*.arrow
DEFAULT_ARROW_PATH_2 = "dataset/*.arrow"


# BACKTEST_ARROW_PATH = "/rds/general/user/hq122/ephemeral/dataset_4/*.arrow"
# BACKTEST_TEST_ARROW_PATH = "/rds/general/user/hq122/ephemeral/dataset_3/*.arrow"

BACKTEST_ARROW_PATH = "dataset/*.arrow"
BACKTEST_TEST_ARROW_PATH = "dataset/*.arrow"

DEFAULT_BAR_SIZE_TRAIN = "5min"
DEFAULT_BAR_SIZE_BACKTEST = "5min"
DEFAULT_OUTPUT_DIR = "data_metals"
DEFAULT_CHUNK_ROWS = 10_000_000
DEFAULT_N_LEVEL = 10



# Training Date Defaults 2025
# TRAIN_START = "2025-03-29"
# TRAIN_END = "2025-12-01"
# TRAIN_TEST_START = "2025-12-02"
# TRAIN_TEST_END = "2026-03-01"

# Training Date Defaults 2022
# TRAIN_START = "2022-02-01"
# TRAIN_END = "2022-10-01"
# TRAIN_TEST_START = "2022-10-03"
# TRAIN_TEST_END = "2022-12-31"

# Training Date Defaults 2021
# TRAIN_START = "2021-01-01"
# TRAIN_END = "2021-11-01"
# TRAIN_TEST_START = "2021-11-02"
# TRAIN_TEST_END = "2021-12-31"

#############################

# Backtest Date Defaults 2025
BACKTEST_TRAIN_START = "2025-09-01"
BACKTEST_TRAIN_END = "2025-12-01"
BACKTEST_TEST_START = "2025-12-02"
BACKTEST_TEST_END = "2026-03-01"

# Backtest Date Defaults 2022
# BACKTEST_TRAIN_START = "2022-02-01"
# BACKTEST_TRAIN_END = "2022-10-01"
# BACKTEST_TEST_START = "2022-10-03"
# BACKTEST_TEST_END = "2022-12-31"

# Backtest Date Defaults total
# BACKTEST_TRAIN_START = "2021-01-01"
# BACKTEST_TRAIN_END = "2021-11-01"
# BACKTEST_TEST_START = "2022-02-01"
# BACKTEST_TEST_END = "2022-10-01"

# Nickel crisis analysis window (LME nickel trading suspended 2022-03-08..03-16)
NICKEL_CRISIS_START = "2022-03-01"
NICKEL_CRISIS_END = "2022-03-25"


# Model Defaults
DEFAULT_MODEL = "GraphTransformerJoint" # GraphTransformerJointNoAxial, GraphTransformerJointAblationAverage "SimpleNN", "Transformer", "GraphTransformer", "GraphFactorTransformer","GraphTransformerAbalation", "GraphTransformerAbalationAverage", "GraphAblationTransformerAxial", "GraphTransformerDual"
DEFAULT_HEATMAP_MODEL = [] # PairwiseAxialTransformers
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


# Paths
DEFAULT_CHECKPOINT_DIR = "model_weights"
DEFAULT_CACHE_DIR = "/rds/general/user/hq122/ephemeral/cache"
DEFAULT_SAE_CHECKPOINT_DIR = "model_weights/sae/sae_expansion32_l10.001.pt"

# =========================================================================
# Backtest: Neural Model Flags (GraphTransformer default True, others False)
# =========================================================================
DEFAULT_USE_GRAPH_TRANSFORMER = False
DEFAULT_USE_GRAPH_TRANSFORMER_ABALATION = False
DEFAULT_USE_GRAPH_TRANSFORMER_ABALATION_AVERAGE = False
DEFAULT_USE_GRAPH_TRANSFORMER_ABALATION_AXIAL = False
DEFAULT_USE_GRAPH_FACTOR_TRANSFORMER = False
DEFAULT_USE_GRAPH_TRANSFORMER_DUAL = False
DEFAULT_USE_TRANSFORMER = True
DEFAULT_USE_SIMPLE_NN = False
DEFAULT_USE_NEURAL_COV = False
DEFAULT_VOL_MODE = "joint_variance_predictor" #joint_variance_predictor, variance_predictor, oracle, historical

# =========================================================================
# Backtest: Classical Baseline Flags (all default False)
# =========================================================================
DEFAULT_USE_EWMA = True
DEFAULT_USE_DCC_GARCH = True
DEFAULT_USE_HAR_DRD = True
DEFAULT_USE_VHAR = True 
DEFAULT_USE_MLE = False
DEFAULT_USE_LS = False
DEFAULT_USE_QIS = False
DEFAULT_USE_HIST_AVG_HY = False
DEFAULT_USE_HIST_AVG_BASIC = False
DEFAULT_USE_ORACLE_AVG = False
DEFAULT_USE_PREV_DAY_HY = False
DEFAULT_USE_IDENTITY = False

# =========================================================================
# Backtest: Realized-Kernel (HY-style) Baseline Flags (all default False)
# =========================================================================
DEFAULT_USE_HAR_DRD_HY   = False
DEFAULT_USE_VHAR_HY      = False
DEFAULT_USE_DCC_GARCH_HY = False
DEFAULT_USE_EWMA_HY      = False
DEFAULT_USE_MLE_HY       = False
DEFAULT_USE_LS_HY        = False
DEFAULT_USE_QIS_HY       = False

# New HAR-Q and Semi-HAR family
DEFAULT_USE_VHARQ        = True
DEFAULT_USE_HARQ_DRD     = True
DEFAULT_USE_SEMI_HAR     = False
DEFAULT_USE_SEMI_VHAR    = False
DEFAULT_USE_MHEAVY       = False
DEFAULT_USE_CHOL_MF      = False
DEFAULT_USE_HAR_DRD_MF   = True

# =========================================================================
# Backtest: Neural Model Checkpoint Paths
# =========================================================================
DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER  = "/rds/general/user/hq122/home/ArticLake_Covar/model_weights/GraphTransformerJoint_w2040_t102_s102_bar5min_m5t4_FullCovGMVx50.0+FisherZHuberx10.0+EigenvalueBarrierx10.0+VolQLikex1.0+LogHuberLossx5.0_20260606_150146_best.pt"
DEFAULT_CHECKPOINT_GRAPH_FACTOR_TRANSFORMER = "/rds/general/user/hq122/home/ArticLake_Covar/model_weights/GraphFactorTransformer_w2040_t102_s102_bar5min_m5t10_Steinx1.0+GMVPortfoliox1.0+EigenvalueBarrierx0.1_20260503_015510_best.pt"
DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_ABLATION = ""
# DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_ABLATION_AVERAGE = "/rds/general/user/hq122/home/ArticLake_Covar/model_weights/GraphTransformerAbalationAverage_w2040_t102_s102_bar5min_m5t10_GMVPortfoliox1.0+FisherZHuberx2.0+EigenvalueBarrierx1.0_20260518_184618_last.pt"
DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_ABLATION_AVERAGE = "/rds/general/user/hq122/home/ArticLake_Covar/model_weights/GraphTransformerAbalationAverage_w2040_t102_s102_bar5min_m5t4_GMVPortfoliox1.0+FisherZHuberx1.0+EigenvalueBarrierx10.0_20260530_134612_last.pt"
DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_ABLATION_AXIAL = "/rds/general/user/hq122/home/ArticLake_Covar/model_weights/GraphAblationTransformerAxial_w2040_t102_s102_bar5min_m5t10_GMVPortfoliox2.0+EigenvalueBarrierx0.25+WeightedOffDiagonalx1.0_20260504_135219_best.pt"
DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_DUAL = "/rds/general/user/hq122/home/ArticLake_Covar/model_weights/GraphTransformerDual_w2040_t102_s102_bar5min_m5t10_GMVPortfoliox1.0+FisherZHuberx2.0+EigenvalueBarrierx1.0+DualMatrixx1.0_20260515_212808_last.pt"
DEFAULT_CHECKPOINT_TRANSFORMER = "model_weights/transformer.pt"
DEFAULT_CHECKPOINT_SIMPLE_NN = "model_weights/simple_nn.pt"
DEFAULT_CHECKPOINT_NEURAL_COV = "model_weights/neural_cov.pt"


# =========================================================================
# Backtest: Classical Model Hyperparameters
# =========================================================================
DEFAULT_HAR_SHORT_WIN = 102
DEFAULT_HAR_MED_WIN = 510 * 2
DEFAULT_HAR_LONG_WIN = 2040 * 4
# DEFAULT_HAR_SHORT_WIN = 216
# DEFAULT_HAR_MED_WIN = 1080
# DEFAULT_HAR_LONG_WIN = 2040 * 4

DEFAULT_VHAR_SHORT_WIN = 102
DEFAULT_VHAR_MED_WIN = 510 
DEFAULT_VHAR_LONG_WIN = 2040 * 4

# DEFAULT_VHAR_SHORT_WIN = 216
# DEFAULT_VHAR_MED_WIN = 1080
# DEFAULT_VHAR_LONG_WIN = 2040 * 4

DEFAULT_EWMA_ALPHA = 0.5

# =========================================================================
# Backtest: Variance Predictor
# =========================================================================
DEFAULT_USE_VARIANCE_PREDICTOR = True
DEFAULT_CHECKPOINT_VARIANCE_PREDICTOR = "model_weights/VariancePredictor_w2040_t102_s102_bar5min_m5t4_None_20260530_135012_best.pt"

# =========================================================================
# Backtest: learned eigenvalue shrinkage (post-processing on predicted cov)
# =========================================================================
DEFAULT_USE_EIGEN_SHRINKAGE = False
DEFAULT_CHECKPOINT_EIGEN_SHRINKAGE = "model_weights/eigen_shrinkage_mlp.pt"

# =========================================================================
# Backtest: GraphTransformerJoint (joint correlation + variance model)
# =========================================================================
DEFAULT_USE_GRAPH_TRANSFORMER_JOINT        = True
DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_JOINT = "/rds/general/user/hq122/home/ArticLake_Covar/model_weights/GraphTransformerJoint_w2040_t102_s102_bar5min_m5t4_FullCovGMVx50.0+FisherZHuberx10.0+EigenvalueBarrierx10.0+VolQLikex1.0+LogHuberLossx1.0_20260530_234216_best.pt" # the 2025 best parameter
# DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_JOINT = "/rds/general/user/hq122/home/ArticLake_Covar/model_weights/GraphTransformerJoint_w2040_t102_s102_bar5min_m5t4_FullCovGMVx50.0+FisherZHuberx10.0+EigenvalueBarrierx10.0+VolQLikex1.0+LogHuberLossx1.0_20260611_195648_last.pt" # the 2021 best parameter

DEFAULT_USE_GRAPH_TRANSFORMER_JOINT_ABLATION_AVERAGE        = True
DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_JOINT_ABLATION_AVERAGE = "/rds/general/user/hq122/home/ArticLake_Covar/model_weights/GraphTransformerJointAblationAverage_w2040_t102_s102_bar5min_m5t4_FullCovGMVx50.0+FisherZHuberx10.0+EigenvalueBarrierx10.0+VolQLikex1.0+LogHuberLossx5.0_20260531_224758_last.pt"

# =========================================================================
# Backtest: GraphTransformerJointAblationNoAxial (ablation: no axial transformers)
# =========================================================================
DEFAULT_USE_GRAPH_TRANSFORMER_JOINT_NO_AXIAL        = True
DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_JOINT_NO_AXIAL = "/rds/general/user/hq122/home/ArticLake_Covar/model_weights/GraphTransformerJointNoAxial_w2040_t102_s102_bar5min_m5t4_FullCovGMVx50.0+FisherZHuberx10.0+EigenvalueBarrierx10.0+VolQLikex1.0+LogHuberLossx5.0_20260531_230930_last.pt"

# Joint Variance Predictor: uses GraphTransformerJoint's vol head as D_pred source
DEFAULT_USE_JOINT_VARIANCE_PREDICTOR        = True
DEFAULT_CHECKPOINT_JOINT_VARIANCE_PREDICTOR = DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_JOINT

# =========================================================================
# Backtest: Portfolio Weight Mode
# =========================================================================
DEFAULT_WEIGHT_MODE = "long_only" # "long_only", "short_only", "long_short", "unlimited"
DEFAULT_MAX_LEVERAGE = 5.0
