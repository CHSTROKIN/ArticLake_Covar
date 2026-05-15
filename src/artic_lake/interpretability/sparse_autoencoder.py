"""Module 3: Sparse Autoencoder for monosemantic latent feature discovery in Z activations."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import List, Optional, Dict, Tuple


class SparseAutoencoder(nn.Module):
    """
    Anthropic-style overcomplete sparse autoencoder.

    Encoder: Linear → ReLU (produces sparse feature activations)
    Decoder: Linear with no bias, columns L2-normalized after each step
    Loss: MSE reconstruction + L1 sparsity penalty
    """

    def __init__(self, d_in: int, expansion: int = 8, l1_coef: float = 1e-3):
        super().__init__()
        d_hidden = expansion * d_in
        self.encoder = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.ReLU(),
        )
        self.decoder = nn.Linear(d_hidden, d_in, bias=False)
        self.l1_coef = l1_coef
        self.d_in = d_in
        self.d_hidden = d_hidden

    def normalize_decoder(self):
        """L2-normalize decoder columns — called after each optimizer step."""
        with torch.no_grad():
            norms = self.decoder.weight.data.norm(dim=0, keepdim=True).clamp(min=1e-8)
            self.decoder.weight.data.div_(norms)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [..., d_in]
        Returns:
            x_hat: reconstruction [..., d_in]
            f:     sparse features [..., d_hidden]
            loss:  scalar MSE + L1
        """
        f = self.encoder(x)
        x_hat = self.decoder(f)
        loss = F.mse_loss(x_hat, x) + self.l1_coef * f.abs().mean()
        return x_hat, f, loss


class ZCollector:
    """
    PyTorch forward hook that captures Z activations from model.row_transformer.

    The row_transformer receives input of shape [B*N, N, D] and outputs the same.
    We reshape to [B, N, N, D] before buffering.
    """

    def __init__(self, model, n_assets: int, d_model: int):
        self.n_assets = n_assets
        self.d_model = d_model
        self.buffer: List[torch.Tensor] = []
        self._hook = model.row_transformer.register_forward_hook(self._save)

    def _save(self, module, input, output):
        n = self.n_assets
        d = self.d_model
        # output: [B*N, N, D] → [B, N, N, D]
        bn = output.shape[0]
        b = bn // n
        z = output.detach().reshape(b, n, n, d).cpu()
        self.buffer.append(z)

    def get_data(self) -> np.ndarray:
        """Returns [M, N, N, D] concatenated activations."""
        return torch.cat(self.buffer, dim=0).numpy()

    def clear(self):
        self.buffer.clear()

    def remove(self):
        self._hook.remove()


class SAEInterpreter:
    """Interprets trained SAE features in terms of asset pairs and market observables."""

    def activation_frequency(
        self, sae: SparseAutoencoder, z_data: np.ndarray
    ) -> np.ndarray:
        """
        Fraction of (sample, i, j) tokens on which each SAE feature fires (> 0).

        Args:
            z_data: [M, N, N, D] collected Z activations
        Returns:
            [d_hidden] array of activation frequencies in [0, 1]
        """
        sae.eval()
        device = next(sae.parameters()).device
        m, n1, n2, d = z_data.shape
        z_flat = torch.tensor(
            z_data.reshape(-1, d), dtype=torch.float32, device=device
        )
        with torch.no_grad():
            _, f, _ = sae(z_flat)  # [M*N*N, d_hidden]
        active = (f > 0).float().mean(dim=0).cpu().numpy()  # [d_hidden]
        return active

    def top_activating_samples(
        self,
        sae: SparseAutoencoder,
        z_data: np.ndarray,
        feature_idx: int,
        k: int = 20,
    ) -> List[Tuple[int, int, int]]:
        """
        Returns top-k (sample_idx, i_asset, j_asset) tuples where feature_idx
        fires most strongly.
        """
        sae.eval()
        device = next(sae.parameters()).device
        m, n1, n2, d = z_data.shape
        z_flat = torch.tensor(
            z_data.reshape(-1, d), dtype=torch.float32, device=device
        )
        with torch.no_grad():
            _, f, _ = sae(z_flat)
        acts = f[:, feature_idx].cpu().numpy()  # [M*N*N]
        top_k_flat = np.argsort(acts)[-k:][::-1]

        results = []
        for flat_idx in top_k_flat:
            sample_idx = flat_idx // (n1 * n2)
            rem = flat_idx % (n1 * n2)
            i = rem // n2
            j = rem % n2
            results.append((int(sample_idx), int(i), int(j)))
        return results

    def feature_asset_heatmap(
        self,
        sae: SparseAutoencoder,
        z_data: np.ndarray,
        feature_idx: int,
        asset_names: List[str],
        out_dir: Path,
    ) -> Path:
        """
        For a given SAE feature, plot which (i,j) asset pairs most strongly activate it.
        Saves feature_{feature_idx}_asset_heatmap.png.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        sae.eval()
        device = next(sae.parameters()).device
        m, n1, n2, d = z_data.shape
        z_flat = torch.tensor(
            z_data.reshape(-1, d), dtype=torch.float32, device=device
        )
        with torch.no_grad():
            _, f, _ = sae(z_flat)
        acts = f[:, feature_idx].cpu().numpy().reshape(m, n1, n2)
        mean_acts = acts.mean(axis=0)  # [N, N]

        fig, ax = plt.subplots(figsize=(max(7, n1 * 0.55), max(6, n1 * 0.5)))
        im = ax.imshow(mean_acts, cmap="viridis", aspect="auto")
        plt.colorbar(im, ax=ax, label="Mean activation")
        ax.set_xticks(range(n1))
        ax.set_yticks(range(n1))
        ax.set_xticklabels(asset_names[:n1], rotation=45, ha="right", fontsize=6)
        ax.set_yticklabels(asset_names[:n1], fontsize=6)
        ax.set_title(f"SAE Feature {feature_idx}: Mean Activation per Asset Pair", fontsize=9)
        plt.tight_layout()
        save_path = out_dir / f"feature_{feature_idx}_asset_heatmap.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return save_path

    def activation_frequency_plot(
        self,
        freq: np.ndarray,
        out_dir: Path,
    ) -> Path:
        """Bar chart of per-feature activation frequency. Saves feature_activation_freq.png."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.bar(np.arange(len(freq)), np.sort(freq)[::-1], width=1.0, color="steelblue")
        ax.axhline(0.05, color="red", lw=1, linestyle="--", label="5% threshold")
        ax.set_xlabel("Feature (sorted by frequency)")
        ax.set_ylabel("Activation frequency")
        ax.set_title("SAE Feature Activation Frequency (sorted)")
        ax.legend()
        plt.tight_layout()
        save_path = out_dir / "feature_activation_freq.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return save_path

    def correlate_with_observables(
        self,
        sae: SparseAutoencoder,
        z_data: np.ndarray,
        observables: Dict[str, np.ndarray],
        out_dir: Path,
    ) -> np.ndarray:
        """
        Compute Spearman rank correlation between each SAE feature's mean activation
        per sample and each observable timeseries.

        Args:
            z_data:      [M, N, N, D] activations (M = number of time steps / samples)
            observables: dict {name: [M] array} — e.g. realized_vol, spread, term_slope
        Returns:
            corr_matrix: [n_features, n_observables] Spearman correlations
        """
        from scipy.stats import spearmanr

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        sae.eval()
        device = next(sae.parameters()).device
        m, n1, n2, d = z_data.shape
        z_flat = torch.tensor(
            z_data.reshape(-1, d), dtype=torch.float32, device=device
        )
        with torch.no_grad():
            _, f, _ = sae(z_flat)
        # Mean activation per sample: [M, d_hidden]
        f_per_sample = f.cpu().numpy().reshape(m, n1 * n2, -1).mean(axis=1)

        obs_names = list(observables.keys())
        obs_matrix = np.stack([observables[k] for k in obs_names], axis=1)  # [M, n_obs]

        n_features = f_per_sample.shape[1]
        n_obs = len(obs_names)
        corr_matrix = np.zeros((n_features, n_obs))

        for feat_i in range(n_features):
            for obs_j in range(n_obs):
                r, _ = spearmanr(f_per_sample[:, feat_i], obs_matrix[:, obs_j])
                corr_matrix[feat_i, obs_j] = r if not np.isnan(r) else 0.0

        # Plot
        fig, ax = plt.subplots(figsize=(max(6, n_obs * 1.2), max(8, n_features * 0.08)))
        im = ax.imshow(corr_matrix, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
        plt.colorbar(im, ax=ax, label="Spearman ρ")
        ax.set_xticks(range(n_obs))
        ax.set_xticklabels(obs_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticks([])
        ax.set_ylabel(f"SAE Features ({n_features})")
        ax.set_title("SAE Feature ↔ Market Observable Correlation", fontsize=10)
        plt.tight_layout()
        save_path = out_dir / "feature_observable_correlation.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

        np.save(out_dir / "feature_observable_corr_matrix.npy", corr_matrix)
        return corr_matrix
