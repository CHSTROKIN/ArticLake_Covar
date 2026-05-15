"""Module 1: Cross-lag attention analysis for lead-lag relationship discovery."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch
from pathlib import Path
from typing import List, Optional


class AttentionAnalyzer:
    """
    Extracts and visualizes the full [N, N, L_max] cross-lag attention tensor
    from a GraphTransformer to identify lead-lag directionality between asset pairs.
    """

    def collect(self, model, loader, n_samples: int = 500) -> np.ndarray:
        """
        Run the model over batches to accumulate last_attention [N, N, L_max].

        Returns mean_attn: [N, N, L_max] averaged over n_samples forward passes.
        """
        model.eval()
        model.save_full_attention = False  # use the light-weight mean cache
        attn_accum = None
        count = 0

        with torch.no_grad():
            for batch in loader:
                if count >= n_samples:
                    break
                x = batch[0].to(next(model.parameters()).device)
                model(x)
                attn = model.last_attention.cpu().numpy()  # [N, N, L_max]
                if attn_accum is None:
                    attn_accum = attn.copy()
                else:
                    attn_accum += attn
                count += 1

        if attn_accum is None:
            raise RuntimeError("No batches processed — loader may be empty.")
        return attn_accum / count

    def dominant_lag_matrix(self, mean_attn: np.ndarray) -> np.ndarray:
        """
        Returns [N, N] matrix where entry (i,j) is the lag index at which asset i
        most strongly attends to asset j's history.
        """
        return np.argmax(mean_attn, axis=-1)  # [N, N]

    def total_strength_matrix(self, mean_attn: np.ndarray) -> np.ndarray:
        """Returns [N, N] total attention strength (sum over lags)."""
        return mean_attn.sum(axis=-1)  # [N, N]

    def asymmetry_score(self, mean_attn: np.ndarray) -> np.ndarray:
        """
        Returns [N, N] asymmetry: |dominant_lag(i,j) - dominant_lag(j,i)|.
        High values indicate a true directional lead-lag relationship.
        """
        dom = self.dominant_lag_matrix(mean_attn)
        return np.abs(dom - dom.T).astype(float)

    def plot_lag_decay_grid(
        self,
        mean_attn: np.ndarray,
        asset_names: List[str],
        out_dir: Path,
        max_assets: int = 10,
    ) -> Path:
        """
        N×N subplot grid where each cell shows the attention-weight-vs-lag curve
        for that (i, j) asset pair. Saves lag_decay_grid.png.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        n = min(len(asset_names), max_assets)
        attn = mean_attn[:n, :n, :]
        names = asset_names[:n]
        l_max = attn.shape[-1]
        lags = np.arange(l_max)

        fig, axes = plt.subplots(n, n, figsize=(2.5 * n, 2.0 * n), squeeze=False)
        for i in range(n):
            for j in range(n):
                ax = axes[i][j]
                ax.plot(lags, attn[i, j], lw=0.8, color="steelblue")
                peak = int(np.argmax(attn[i, j]))
                ax.axvline(peak, color="red", lw=0.6, linestyle="--")
                ax.set_xticks([])
                ax.set_yticks([])
                if i == 0:
                    ax.set_title(names[j], fontsize=6, rotation=45, ha="left")
                if j == 0:
                    ax.set_ylabel(names[i], fontsize=6, rotation=0, ha="right", labelpad=20)

        fig.suptitle("Cross-lag Attention Profiles (i → j history)", fontsize=10)
        plt.tight_layout()
        save_path = out_dir / "lag_decay_grid.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return save_path

    def plot_attention_annotated_heatmap(
        self,
        mean_attn: np.ndarray,
        asset_names: List[str],
        out_dir: Path,
    ) -> Path:
        """
        2D heatmap of mean_attn.sum(-1) [N, N] with the dominant lag integer
        annotated inside each cell. Saves attention_heatmap_annotated.png.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        strength = self.total_strength_matrix(mean_attn)   # [N, N]
        dom_lag = self.dominant_lag_matrix(mean_attn)       # [N, N]
        n = strength.shape[0]

        fig, ax = plt.subplots(figsize=(max(8, n * 0.6), max(7, n * 0.55)))
        im = ax.imshow(strength, cmap="YlOrRd", aspect="auto")
        plt.colorbar(im, ax=ax, label="Total attention weight")

        for i in range(n):
            for j in range(n):
                ax.text(
                    j, i, str(dom_lag[i, j]),
                    ha="center", va="center", fontsize=5,
                    color="black" if strength[i, j] < strength.max() * 0.6 else "white",
                )

        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(asset_names, rotation=45, ha="right", fontsize=6)
        ax.set_yticklabels(asset_names, fontsize=6)
        ax.set_title("Attention Strength (cell = total weight; annotation = dominant lag index)", fontsize=9)
        plt.tight_layout()

        save_path = out_dir / "attention_heatmap_annotated.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return save_path

    def plot_lead_lag_asymmetry(
        self,
        mean_attn: np.ndarray,
        asset_names: List[str],
        out_dir: Path,
    ) -> Path:
        """
        Heatmap of |dominant_lag(i,j) - dominant_lag(j,i)|.
        Off-diagonal hot cells reveal directional lead-lag pairs.
        Saves lead_lag_asymmetry.png.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        asym = self.asymmetry_score(mean_attn)
        n = asym.shape[0]

        fig, ax = plt.subplots(figsize=(max(8, n * 0.6), max(7, n * 0.55)))
        im = ax.imshow(asym, cmap="hot_r", aspect="auto")
        plt.colorbar(im, ax=ax, label="|lag(i→j) − lag(j→i)|")

        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{asym[i,j]:.0f}", ha="center", va="center",
                        fontsize=5, color="white" if asym[i, j] > asym.max() * 0.5 else "black")

        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(asset_names, rotation=45, ha="right", fontsize=6)
        ax.set_yticklabels(asset_names, fontsize=6)
        ax.set_title("Lead-lag Asymmetry (higher = stronger directional relationship)", fontsize=9)
        plt.tight_layout()

        save_path = out_dir / "lead_lag_asymmetry.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return save_path

    def run_and_save(
        self,
        model,
        loader,
        asset_names: List[str],
        out_dir: Path,
        n_samples: int = 500,
    ) -> None:
        """Collect attention and save all three plots."""
        attn_dir = Path(out_dir) / "attention"
        attn_dir.mkdir(parents=True, exist_ok=True)

        print(f"[AttentionAnalyzer] Collecting attention over {n_samples} batches...")
        mean_attn = self.collect(model, loader, n_samples)
        np.save(attn_dir / "mean_attention.npy", mean_attn)

        self.plot_lag_decay_grid(mean_attn, asset_names, attn_dir)
        self.plot_attention_annotated_heatmap(mean_attn, asset_names, attn_dir)
        self.plot_lead_lag_asymmetry(mean_attn, asset_names, attn_dir)
        print(f"[AttentionAnalyzer] Saved outputs to {attn_dir}")
