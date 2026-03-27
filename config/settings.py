"""Pydantic configuration settings for ArticLake project."""

from pydantic import BaseModel, Field, validator
from typing import Dict, List, Optional
from pathlib import Path
import os


class DataFetcherConfig(BaseModel):
    """Configuration for data fetching."""
    
    # Yahoo Finance tickers for metals
    tickers: Dict[str, str] = Field(default_factory=lambda: {
        'Copper (Cu)': 'HG=F',
        'Aluminum (Al)': 'ALI=F',
        'Zinc (Zn)': 'ZNC=F',
        'Nickel (Ni)': 'NIC=F',
        'Lead (Pb)': 'LED=F',
        'Tin (Sn)': 'TIN=F',
        'Iron Ore (Fe)': 'TIO=F',
        'Gold': 'GC=F',
        'Silver': 'SI=F',
        'Pa': 'PA=F',
    })
    
    interval: str = "5m"
    period: str = "1mo"
    output_dir: Path = Path("data_metals")
    
    @validator('output_dir', pre=True)
    def resolve_output_dir(cls, v):
        if isinstance(v, str):
            return Path(v)
        return v
    
    class Config:
        arbitrary_types_allowed = True


class DatasetConfig(BaseModel):
    """Configuration for dataset creation."""
    
    window_size: int = Field(default=100, ge=10, le=10000)
    stride: int = Field(default=10, ge=1, le=1000)
    train_split: float = Field(default=0.8, ge=0.5, le=0.95)
    target_assets: List[str] = Field(default_factory=lambda: [
        'Copper (Cu)', 'Aluminum (Al)', 'Gold'
    ])
    fill_method: str = "ffill"  # forward fill or 'drop'
    
    class Config:
        arbitrary_types_allowed = True


class ModelConfig(BaseModel):
    """Base configuration for models."""
    
    name: str
    n_assets: int
    window_size: int
    device: str = "cuda"
    
    class Config:
        arbitrary_types_allowed = True


class SimpleNNConfig(ModelConfig):
    """Configuration for SimpleNN model."""
    
    name: str = "SimpleNN"
    hidden_dim: int = 128
    encoder_dim: int = 64
    
    class Config:
        extra = "forbid"


class TransformerConfig(ModelConfig):
    """Configuration for Transformer model."""
    
    name: str = "TimeSeriesTransformer"
    d_model: int = 32
    n_head: int = 4
    num_layers: int = 2
    
    class Config:
        extra = "forbid"


class GraphTransformerConfig(ModelConfig):
    """Configuration for GraphTransformer model."""
    
    name: str = "GraphTransformer"
    n_metals: int
    n_tenors: int
    d_model: int = 32
    n_head: int = 4
    
    class Config:
        extra = "forbid"


class DCCGARCHConfig(BaseModel):
    """Configuration for DCC-GARCH baseline."""
    
    name: str = "DCCGARCHBaseline"
    # DCC parameters (initial values; overwritten by MLE fit)
    dcc_a: float = Field(default=0.05, ge=0.0, le=1.0)
    dcc_b: float = Field(default=0.93, ge=0.0, le=1.0)
    
    class Config:
        extra = "forbid"


class TrainingConfig(BaseModel):
    """Configuration for training."""
    
    epochs: int = Field(default=50, ge=1, le=1000)
    batch_size: int = Field(default=32, ge=1, le=512)
    learning_rate: float = Field(default=1e-3, ge=1e-6, le=1e-1)
    weight_decay: float = Field(default=0.0, ge=0.0, le=1.0)
    seed: int = 42
    
    # WandB settings
    use_wandb: bool = True
    wandb_project: str = "artic_lake"
    wandb_entity: Optional[str] = None
    
    # Early stopping
    patience: int = 10
    min_delta: float = 1e-4
    
    class Config:
        arbitrary_types_allowed = True


class BacktestConfig(BaseModel):
    """Configuration for backtesting."""
    
    initial_capital: float = 100000.0
    transaction_cost: float = 0.001
    correlation_threshold: float = 0.7
    
    class Config:
        arbitrary_types_allowed = True


class ProjectConfig(BaseModel):
    """Main project configuration."""
    
    project_root: Path = Field(default_factory=lambda: Path(__file__).parent.parent)
    data: DataFetcherConfig = Field(default_factory=DataFetcherConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    
    @validator('project_root', pre=True)
    def resolve_project_root(cls, v):
        if isinstance(v, str):
            return Path(v)
        return v
    
    class Config:
        arbitrary_types_allowed = True


# Global config instance
config = ProjectConfig()
