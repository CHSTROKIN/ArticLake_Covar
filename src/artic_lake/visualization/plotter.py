"""Visualization utilities for correlation analysis."""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import torch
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
        **kwargs,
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
            corr_matrix, annot=annot, cmap="coolwarm", vmin=-1, vmax=1, fmt=".2f", ax=ax, **kwargs
        )

        ax.set_title(title, fontsize=14, fontweight="bold")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        return fig

    def plot_rolling_correlation(
        self,
        rolling_corrs: pd.DataFrame,
        title: str = "Rolling Correlation",
        save_path: Optional[Path] = None,
        **kwargs,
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

        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Correlation")
        ax.legend(loc="lower left")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        return fig

    def plot_price_history(
        self,
        prices: pd.DataFrame,
        normalize: bool = True,
        title: str = "Price History",
        save_path: Optional[Path] = None,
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
            y_label = "Relative Price (Start = 100)"
        else:
            plot_data = prices
            y_label = "Price"

        for col in plot_data.columns:
            ax.plot(plot_data.index, plot_data[col], label=col, linewidth=1.5)

        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel(y_label)
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        return fig

    def plot_prediction_comparison(
        self,
        true_corr: np.ndarray,
        pred_corr: np.ndarray,
        title: str = "Prediction vs Ground Truth",
        save_path: Optional[Path] = None,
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
        sns.heatmap(true_corr, annot=False, cmap="coolwarm", vmin=-1, vmax=1, ax=axes[0])
        axes[0].set_title("Ground Truth", fontsize=12, fontweight="bold")

        # Predicted correlation
        sns.heatmap(pred_corr, annot=False, cmap="coolwarm", vmin=-1, vmax=1, ax=axes[1])
        axes[1].set_title("Predicted", fontsize=12, fontweight="bold")

        fig.suptitle(title, fontsize=14, fontweight="bold")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        return fig

    def plot_training_history(
        self, history: List[dict], save_path: Optional[Path] = None
    ) -> plt.Figure:
        """Plot training history (loss curves).

        Args:
            history: List of dicts with 'train_loss', 'test_loss', 'off_diag_rmse'
            save_path: Path to save figure

        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        epochs = [h["epoch"] for h in history]
        train_loss = [h["train_loss"] for h in history]
        test_loss = [h.get("test_loss", [h["train_loss"]] * len(epochs)) for h in history]

        # Loss plot
        axes[0].plot(epochs, train_loss, label="Train Loss")
        axes[0].plot(epochs, test_loss, label="Test Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].set_title("Training & Test Loss", fontsize=12, fontweight="bold")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # RMSE plot
        if "off_diag_rmse" in history[0]:
            rmse = [h["off_diag_rmse"] for h in history]
            axes[1].plot(epochs, rmse, color="green")
            axes[1].set_xlabel("Epoch")
            axes[1].set_ylabel("Off-diagonal RMSE")
            axes[1].set_title("Off-diagonal RMSE", fontsize=12, fontweight="bold")
            axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        return fig

    def plot_model_comparison(
        self,
        results: dict,
        metric: str = "off_diag_rmse",
        title: str = "Model Comparison",
        save_path: Optional[Path] = None,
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

        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.tick_params(axis="x", rotation=45)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        return fig

    def plot_learned_graph(
        self,
        adj_mask: torch.Tensor,
        asset_names: List[str],
        title: str = "Learned Graph Adjacency",
        save_path: Optional[Path] = None,
    ) -> plt.Figure:
        """Plot the learned graph adjacency mask using networkx and a heatmap.

        Args:
            adj_mask: The learned adjacency mask tensor from the model
            asset_names: List of asset names for node labels
            title: Plot title
            save_path: Path to save figure

        Returns:
            Matplotlib figure
        """
        import networkx as nx

        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        # Convert mask to probabilities/weights
        # Avoid exploding values by capping
        mask_np = adj_mask.detach().cpu().numpy()
        weights = np.exp(mask_np - np.max(mask_np))

        # --- Left Subplot: Heatmap of Weights ---
        sns.heatmap(
            weights,
            annot=True,
            fmt=".3f",
            cmap="viridis",
            xticklabels=asset_names,
            yticklabels=asset_names,
            ax=axes[0],
        )
        axes[0].set_title("Edge Weights Heatmap", fontsize=12, fontweight="bold")

        # --- Right Subplot: Network Graph ---
        ax_graph = axes[1]
        G = nx.DiGraph() if not np.allclose(weights, weights.T) else nx.Graph()

        n_assets = len(asset_names)
        for i in range(n_assets):
            G.add_node(i, label=asset_names[i])

        for i in range(n_assets):
            for j in range(n_assets):
                if weights[i, j] > 0.05:  # Threshold to avoid dense weak edges
                    G.add_edge(i, j, weight=weights[i, j])

        # Draw graph
        pos = nx.spring_layout(G, seed=42)

        # Edge widths based on weight
        edges = G.edges()
        if edges:
            edge_weights = [G[u][v]["weight"] * 5 for u, v in edges]
            nx.draw_networkx_edges(
                G,
                pos,
                ax=ax_graph,
                edgelist=edges,
                width=edge_weights,
                alpha=0.6,
                edge_color="gray",
                arrows=True,
                arrowsize=20,
            )

            # Print physical edge text weights
            edge_labels = {(u, v): f"{G[u][v]['weight']:.2f}" for u, v in edges}
            nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, ax=ax_graph, font_size=9)

        # Draw nodes and labels
        nx.draw_networkx_nodes(G, pos, ax=ax_graph, node_color="skyblue", node_size=3000, alpha=0.9)
        labels = nx.get_node_attributes(G, "label")
        nx.draw_networkx_labels(
            G, pos, labels=labels, ax=ax_graph, font_size=11, font_weight="bold"
        )

        ax_graph.set_title("Network Graph Representation", fontsize=12, fontweight="bold")
        ax_graph.axis("off")

        fig.suptitle(title, fontsize=16, fontweight="bold")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")

        return fig

    def plot_learned_graph_transformer(
        self,
        attention_matrix: torch.Tensor,
        asset_names: List[str],
        title: str = "Learned Lead-Lag Attention Graph",
        save_path: Optional[Path] = None,
    ):
        import networkx as nx
        import matplotlib.pyplot as plt
        import seaborn as sns
        import numpy as np

        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        # Use the passed-in probability matrix directly; no exp conversion needed
        weights = attention_matrix.detach().cpu().numpy()

        # --- Left Subplot: Heatmap of Weights ---
        sns.heatmap(
            weights,
            annot=True,
            fmt=".2f",
            cmap="viridis",
            xticklabels=asset_names,
            yticklabels=asset_names,
            ax=axes[0],
        )
        axes[0].set_title("Lead-Lag Attention Heatmap", fontsize=12, fontweight="bold")

        # --- Right Subplot: Network Graph ---
        ax_graph = axes[1]
        # Attention is generally asymmetric (A->B != B->A), so use a directed graph
        G = nx.DiGraph()

        n_assets = len(asset_names)
        for i in range(n_assets):
            G.add_node(i, label=asset_names[i])

        # Threshold tuning: softmax spreads weights, so 0.05 may not filter noise enough.
        # Compute a dynamic baseline threshold from the number of assets (e.g. 1.5x mean weight).
        threshold = (1.0 / n_assets) * 1.5
        for i in range(n_assets):
            for j in range(n_assets):
                if i != j and weights[i, j] > threshold:  
                    G.add_edge(i, j, weight=weights[i, j])

        # Draw graph
        pos = nx.spring_layout(G, seed=42)

        # Edge widths based on weight
        edges = G.edges()
        if edges:
            # Scale line width up for better visibility
            edge_widths = [G[u][v]["weight"] * 10 for u, v in edges]
            nx.draw_networkx_edges(
                G, pos, ax=ax_graph, edgelist=edges, 
                width=edge_widths, alpha=0.6, edge_color="gray", 
                arrows=True, arrowsize=20, connectionstyle="arc3,rad=0.1" # Curve edges to avoid bidirectional overlap
            )

            edge_labels = {(u, v): f"{G[u][v]['weight']:.2f}" for u, v in edges}
            nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, ax=ax_graph, font_size=8)

        nx.draw_networkx_nodes(G, pos, ax=ax_graph, node_color="skyblue", node_size=3000, alpha=0.9)
        labels = nx.get_node_attributes(G, "label")
        nx.draw_networkx_labels(G, pos, labels=labels, ax=ax_graph, font_size=10, font_weight="bold")

        ax_graph.set_title("Directed Lead-Lag Network", fontsize=12, fontweight="bold")
        ax_graph.axis("off")

        fig.suptitle(title, fontsize=16, fontweight="bold")
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return fig


def plot_subplot_prices(
    prices: pd.DataFrame, n_cols: int = 2, save_path: Optional[Path] = None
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
        axes[i].set_title(col, fontweight="bold")
        axes[i].grid(True, linestyle="--", alpha=0.6)
        axes[i].tick_params(axis="x", rotation=30)

    # Remove empty subplots
    for i in range(n_assets, len(axes)):
        fig.delaxes(axes[i])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
