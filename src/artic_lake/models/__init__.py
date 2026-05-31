"""Models module for ArticLake project."""

from .base import BaseModel, PSDDecoder, EWMABaseline
from .simple_nn import SimpleNN
from .transformer import TimeSeriesTransformer
from .graph_transformer import GraphTransformer
from .dcc_garch import DCCGARCHBaseline
from .har_drd import HARDRDBaseline
from .neural_cov_cleaner import NeuralCovarianceCleaner, NeuralCovPredictor
from .gat import GraphAttention
from .graph_factor_transformer import GraphFactorTransformer
from .average import AverageOracleBaseline, HistoricalAverageBaseline, HistoricalBasicBaseline, PreviousDayHYBaseline, IdentityBaseline
from .graph_ablation_4a import GraphTransformerAbalation
from .graph_ablation_4b import GraphTransformerAbalationAverage
from .graph_abalation_axial import GraphAblationTransformerAxial
from .hy_baselines import (
    realized_kernel_cov,
    realized_kernel_corr,
    HARDRDHYBaseline,
    VHARHYBaseline,
    DCCGARCHHYBaseline,
    EWMAHYBaseline,
    MLEHYBaseline,
    LSHYBaseline,
    QISHYBaseline,
)
from .variance_predictor import VariancePredictor
from .graph_transformer_dual import GraphTransformerDual
from .graph_transformer_joint import GraphTransformerJoint
from .graph_transformer_joint_ablation_average import GraphTransformerJointAblationAverage
from .eigen_shrinkage import EigenShrinkageNet, apply_eigen_shrinkage
__all__ = [
    "BaseModel",
    "PSDDecoder",
    "EWMABaseline",
    "DCCGARCHBaseline",
    "SimpleNN",
    "TimeSeriesTransformer",
    "GraphTransformer",
    "NeuralCovarianceCleaner",
    "NeuralCovPredictor",
    "HARDRDBaseline",
    "GraphAttention",
    "GraphFactorTransformer",
    "GraphTransformerAbalation",
    "GraphTransformerAbalationAverage",
    "GraphAblationTransformerAxial",
    "realized_kernel_cov",
    "realized_kernel_corr",
    "HARDRDHYBaseline",
    "VHARHYBaseline",
    "DCCGARCHHYBaseline",
    "EWMAHYBaseline",
    "MLEHYBaseline",
    "LSHYBaseline",
    "QISHYBaseline",
    "VariancePredictor",
    "GraphTransformerDual",
    "GraphTransformerJoint",
    "GraphTransformerJointAblationAverage",
    "EigenShrinkageNet",
    "apply_eigen_shrinkage",
]
