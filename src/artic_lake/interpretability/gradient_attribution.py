"""Module 4: Cholesky gradient attribution — which L entries drive portfolio decisions."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from pathlib import Path
from typing import List, Optional


class GradientAttributor:
    """
    Backpropagates scalar portfolio metrics through the Cholesky factor L to
    identify which pairwise lower-triangular entries most influence predictions.

    Requires L.retain_grad() to have been called during the forward pass, which
    is handled automatically by GraphTransformer._decode() when grad is enabled.
    """

    def compute_grad_portfolio_variance(
        self,
        model,
        x: torch.Tensor,
        w: torch.Tensor,
    ) -> np.ndarray:
        """
        Compute |∂(w^T C w)/∂L_ij| for a single batch.

        Args:
            x: [B, T, N, F] input features (on correct device)
            w: [N] portfolio weight vector (on correct device)
        Returns:
            [N, N] mean absolute gradient w.r.t. L, averaged over batch
        """
        was_training = model.training
        model.train()  # cuDNN RNN backward requires training mode
        try:
            with torch.enable_grad():
                C = model(x)           # [B, N, N]; also sets model._last_L
                L = model._last_L      # [B, N, N], retain_grad was called

                # w^T C w per sample, then mean
                wCw = torch.einsum('i,bij,j->b', w, C, w)
                loss = wCw.mean()
                loss.backward()
        finally:
            if not was_training:
                model.eval()

        if L.grad is None:
            return np.zeros((model.n_assets, model.n_assets))

        grad_L = L.grad.abs().mean(dim=0).detach().cpu().numpy()  # [N, N]
        return grad_L

    def compute_grad_pair_correlation(
        self,
        model,
        x: torch.Tensor,
        asset_i: int,
        asset_j: int,
    ) -> np.ndarray:
        """
        Compute |∂C_{ij}/∂L_kl| for a single batch.

        Returns:
            [N, N] mean absolute gradient
        """
        was_training = model.training
        model.train()  # cuDNN RNN backward requires training mode
        try:
            with torch.enable_grad():
                C = model(x)
                L = model._last_L

                loss = C[:, asset_i, asset_j].mean()
                loss.backward()
        finally:
            if not was_training:
                model.eval()

        if L.grad is None:
            return np.zeros((model.n_assets, model.n_assets))

        return L.grad.abs().mean(dim=0).detach().cpu().numpy()

    def plot_attribution_heatmap(
        self,
        grad_L: np.ndarray,
        asset_names: List[str],
        title: str,
        out_dir: Path,
        filename: str = "attribution_heatmap.png",
    ) -> Path:
        """
        [N, N] heatmap of |grad L| with top-5 entries annotated.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        n = grad_L.shape[0]
        fig, ax = plt.subplots(figsize=(max(8, n * 0.6), max(7, n * 0.55)))
        im = ax.imshow(grad_L, cmap="plasma", aspect="auto")
        plt.colorbar(im, ax=ax, label="|∂target/∂L_ij|")

        # Annotate top-5 entries
        flat_idx = np.argsort(grad_L.ravel())[-5:]
        for fi in flat_idx:
            i, j = fi // n, fi % n
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                       fill=False, edgecolor="cyan", lw=1.5))

        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{grad_L[i,j]:.3f}", ha="center", va="center",
                        fontsize=4, color="white" if grad_L[i, j] > grad_L.max() * 0.5 else "black")

        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(asset_names, rotation=45, ha="right", fontsize=6)
        ax.set_yticklabels(asset_names, fontsize=6)
        ax.set_title(title, fontsize=9)
        plt.tight_layout()
        save_path = out_dir / filename
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return save_path

    def run_full_attribution(
        self,
        model,
        loader,
        w: np.ndarray,
        asset_names: List[str],
        out_dir: Path,
        n_samples: int = 100,
    ) -> None:
        """
        Average |grad_L| for portfolio variance over n_samples batches.
        Saves mean and std attribution heatmaps.
        """
        grad_dir = Path(out_dir) / "gradient_attribution"
        grad_dir.mkdir(parents=True, exist_ok=True)

        device = next(model.parameters()).device
        w_t = torch.tensor(w, dtype=torch.float32, device=device)

        grad_accum = []
        count = 0
        for batch in loader:
            if count >= n_samples:
                break
            x = batch[0].to(device)
            # Zero out any existing grads
            model.zero_grad()
            grad_L = self.compute_grad_portfolio_variance(model, x, w_t)
            grad_accum.append(grad_L)
            count += 1

        if not grad_accum:
            raise RuntimeError("No batches processed.")

        grad_stack = np.stack(grad_accum, axis=0)  # [K, N, N]
        mean_grad = grad_stack.mean(axis=0)
        std_grad = grad_stack.std(axis=0)

        np.save(grad_dir / "mean_grad_L.npy", mean_grad)
        np.save(grad_dir / "std_grad_L.npy", std_grad)

        self.plot_attribution_heatmap(
            mean_grad, asset_names,
            "Mean |∂(w^T C w)/∂L_ij| — GMV Portfolio Attribution",
            grad_dir, "attribution_heatmap_mean.png",
        )
        self.plot_attribution_heatmap(
            std_grad, asset_names,
            "Std |∂(w^T C w)/∂L_ij| — Attribution Variance",
            grad_dir, "attribution_heatmap_std.png",
        )
        print(f"[GradientAttributor] Saved outputs to {grad_dir}")
        print(f"  Batches used: {count}, mean |grad_L| max entry: {mean_grad.max():.4f}")
