"""Visualization utilities for correlation analysis."""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Optional, List, Tuple
from pathlib import Path


class CorrelationPlotter:
    """Plotter for correlation matrices and analysis."""
    
    def __init__(self, figsize: Tuple[int, int] = (10, 8), style: str = "seaborn-v0_8-whitegrid"):
        """Initialize plotter.
        
        Args:
            figsize: Default figure size
            style: Matplotlib style
        """
        self.figsize = figsize
        try:
            plt.style.use(style)
        except:
            pass  # Fallback to default
    
    def plot_correlation_heatmap(
        self,
        corr_matrix: np.ndarray,
        title: str = "Correlation Matrix",
        annot: bool = True,
        save_path: Optional[Path] = None,
        **kwargs
    ) -> plt.Figure:
        """Plot correlation heatmap.
        
        Args:
            corr_matrix: Correlation matrix
            title: Plot title
            annot: Whether to annotate cells
            save_path: Path to save figure
            **kwargs: Additional seaborn heatmap kwargs
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        sns.heatmap(
            corr_matrix,
            annot=annot,
            cmap='coolwarm',
            vmin=-1,
            vmax=1,
            fmt=".2f",
            ax=ax,
            **kwargs
        )
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_rolling_correlation(
        self,
        rolling_corrs: pd.DataFrame,
        title: str = "Rolling Correlation",
        save_path: Optional[Path] = None,
        **kwargs
    ) -> plt.Figure:
        """Plot rolling correlation over time.
        
        Args:
            rolling_corrs: DataFrame with rolling correlations
            title: Plot title
            save_path: Path to save figure
            **kwargs: Additional plot kwargs
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        for col in rolling_corrs.columns:
            ax.plot(rolling_corrs.index, rolling_corrs[col], label=col, **kwargs)
        
        ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Correlation')
        ax.legend(loc='lower left')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_price_history(
        self,
        prices: pd.DataFrame,
        normalize: bool = True,
        title: str = "Price History",
        save_path: Optional[Path] = None
    ) -> plt.Figure:
        """Plot price history for multiple assets.
        
        Args:
            prices: Price DataFrame
            normalize: Whether to normalize prices to 100
            title: Plot title
            save_path: Path to save figure
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        if normalize:
            # Normalize to 100
            plot_data = prices.apply(lambda x: x / x.dropna().iloc[0] * 100)
            y_label = 'Relative Price (Start = 100)'
        else:
            plot_data = prices
            y_label = 'Price'
        
        for col in plot_data.columns:
            ax.plot(plot_data.index, plot_data[col], label=col, linewidth=1.5)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel(y_label)
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_prediction_comparison(
        self,
        true_corr: np.ndarray,
        pred_corr: np.ndarray,
        title: str = "Prediction vs Ground Truth",
        save_path: Optional[Path] = None
    ) -> plt.Figure:
        """Plot comparison between true and predicted correlations.
        
        Args:
            true_corr: Ground truth correlation matrix
            pred_corr: Predicted correlation matrix
            title: Plot title
            save_path: Path to save figure
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # True correlation
        sns.heatmap(
            true_corr,
            annot=False,
            cmap='coolwarm',
            vmin=-1,
            vmax=1,
            ax=axes[0]
        )
        axes[0].set_title('Ground Truth', fontsize=12, fontweight='bold')
        
        # Predicted correlation
        sns.heatmap(
            pred_corr,
            annot=False,
            cmap='coolwarm',
            vmin=-1,
            vmax=1,
            ax=axes[1]
        )
        axes[1].set_title('Predicted', fontsize=12, fontweight='bold')
        
        fig.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_training_history(
        self,
        history: List[dict],
        save_path: Optional[Path] = None
    ) -> plt.Figure:
        """Plot training history (loss curves).
        
        Args:
            history: List of dicts with 'train_loss', 'test_loss', 'off_diag_rmse'
            save_path: Path to save figure
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        epochs = [h['epoch'] for h in history]
        train_loss = [h['train_loss'] for h in history]
        test_loss = [h.get('test_loss', [h['train_loss']]*len(epochs)) for h in history]
        
        # Loss plot
        axes[0].plot(epochs, train_loss, label='Train Loss')
        axes[0].plot(epochs, test_loss, label='Test Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training & Test Loss', fontsize=12, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # RMSE plot
        if 'off_diag_rmse' in history[0]:
            rmse = [h['off_diag_rmse'] for h in history]
            axes[1].plot(epochs, rmse, color='green')
            axes[1].set_xlabel('Epoch')
            axes[1].set_ylabel('Off-diagonal RMSE')
            axes[1].set_title('Off-diagonal RMSE', fontsize=12, fontweight='bold')
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig
    
    def plot_model_comparison(
        self,
        results: dict,
        metric: str = "off_diag_rmse",
        title: str = "Model Comparison",
        save_path: Optional[Path] = None
    ) -> plt.Figure:
        """Plot bar chart comparing model performances.
        
        Args:
            results: Dict mapping model name to metrics
            metric: Metric to plot
            title: Plot title
            save_path: Path to save figure
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        names = list(results.keys())
        values = [results[n].get(metric, 0) for n in names]
        
        sns.barplot(x=names, y=values, palette="viridis", ax=ax)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


def plot_subplot_prices(
    prices: pd.DataFrame,
    n_cols: int = 2,
    save_path: Optional[Path] = None
) -> plt.Figure:
    """Plot prices in separate subplots.
    
    Args:
        prices: Price DataFrame
        n_cols: Number of columns
        save_path: Path to save figure
        
    Returns:
        Matplotlib figure
    """
    n_assets = len(prices.columns)
    n_rows = (n_assets + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten()
    
    for i, col in enumerate(prices.columns):
        axes[i].plot(prices.index, prices[col], linewidth=1.5)
        axes[i].set_title(col, fontweight='bold')
        axes[i].grid(True, linestyle='--', alpha=0.6)
        axes[i].tick_params(axis='x', rotation=30)
    
    # Remove empty subplots
    for i in range(n_assets, len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig
