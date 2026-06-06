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
        # Pre-encoder / post-decoder bias (Anthropic-style). Subtracting a learned
        # mean before encoding frees features from having to represent the constant
        # offset, which is a major driver of dense activations. Lives in the raw
        # input space, so decode(f) stays in raw Z space (causal ablation safe).
        self.b_dec = nn.Parameter(torch.zeros(d_in))
        self.l1_coef = l1_coef
        self.d_in = d_in
        self.d_hidden = d_hidden

    def normalize_decoder(self):
        """L2-normalize decoder columns — called after each optimizer step."""
        with torch.no_grad():
            norms = self.decoder.weight.data.norm(dim=0, keepdim=True).clamp(min=1e-8)
            self.decoder.weight.data.div_(norms)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Raw input → sparse feature activations [..., d_hidden]."""
        return self.encoder(x - self.b_dec)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        """Sparse features → reconstruction in raw input space [..., d_in]."""
        return self.decoder(f) + self.b_dec

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [..., d_in]
        Returns:
            x_hat: reconstruction [..., d_in]
            f:     sparse features [..., d_hidden]
            loss:  scalar MSE + L1

        L1 is summed over the feature dim and averaged over the batch (standard
        SAE sparsity penalty). Averaging over the feature dim instead — as a naive
        ``f.abs().mean()`` does — divides the penalty by d_hidden and makes it
        effectively vanish, producing dense codes.
        """
        f = self.encode(x)
        x_hat = self.decode(f)
        loss = F.mse_loss(x_hat, x) + self.l1_coef * f.abs().sum(dim=-1).mean()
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
        np.save(out_dir / "f_per_sample.npy", f_per_sample)
        return corr_matrix, f_per_sample

    def plot_neuron_observable_timeseries(
        self,
        f_per_sample: np.ndarray,
        observables: Dict[str, np.ndarray],
        corr_matrix: np.ndarray,
        out_dir: Path,
        top_k: int = 5,
    ) -> None:
        """Plot neuron activation vs market observables over time for high-correlation neurons.

        Args:
            f_per_sample: [M, d_hidden] mean activation per sample per neuron
            observables:  dict {name: [M]} market observable time series
            corr_matrix:  [d_hidden, n_obs] Spearman ρ from correlate_with_observables
            out_dir:      output directory
            top_k:        number of neurons to select per observable
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        obs_names = list(observables.keys())
        obs_colors = ["tab:red", "tab:orange", "tab:green", "tab:purple", "tab:brown"]

        # Select neurons: top_k by |ρ| for each observable, then deduplicate
        selected = []
        for obs_j, obs_name in enumerate(obs_names):
            top_idx = np.argsort(np.abs(corr_matrix[:, obs_j]))[-top_k:][::-1]
            selected.extend(top_idx.tolist())
        selected_neurons = list(dict.fromkeys(selected))  # preserve order, deduplicate

        def zscore(arr):
            std = arr.std()
            return (arr - arr.mean()) / std if std > 1e-8 else arr - arr.mean()

        M = f_per_sample.shape[0]
        x_axis = np.arange(M)

        for neuron_k in selected_neurons:
            activation = zscore(f_per_sample[:, neuron_k])
            # Find best observable (highest |ρ|) for title
            best_obs_j = int(np.argmax(np.abs(corr_matrix[neuron_k])))
            best_rho = corr_matrix[neuron_k, best_obs_j]

            n_obs = len(obs_names)
            fig, axes = plt.subplots(n_obs, 1, figsize=(14, 3 * n_obs), sharex=True)
            if n_obs == 1:
                axes = [axes]
            fig.suptitle(
                f"Neuron #{neuron_k}  —  strongest correlation: "
                f"{obs_names[best_obs_j]} (ρ={best_rho:.3f})",
                fontsize=10,
            )

            for obs_j, (obs_name, color) in enumerate(zip(obs_names, obs_colors)):
                ax = axes[obs_j]
                obs_vals = zscore(observables[obs_name])
                rho = corr_matrix[neuron_k, obs_j]

                ax2 = ax.twinx()
                ax.plot(x_axis, activation, color="steelblue", lw=0.8, alpha=0.85,
                        label=f"Neuron #{neuron_k} activation")
                ax2.plot(x_axis, obs_vals, color=color, lw=0.8, alpha=0.75,
                         label=f"{obs_name}")
                ax.set_ylabel("Neuron activation (z)", color="steelblue", fontsize=8)
                ax2.set_ylabel(obs_name, color=color, fontsize=8)
                ax.set_title(f"{obs_name}  ρ={rho:.3f}", fontsize=8)
                ax.tick_params(axis="y", labelcolor="steelblue", labelsize=7)
                ax2.tick_params(axis="y", labelcolor=color, labelsize=7)

            axes[-1].set_xlabel("Sample index (time proxy)", fontsize=8)
            plt.tight_layout()
            fig.savefig(out_dir / f"neuron_{neuron_k}_timeseries.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

    def extract_observables(
        self,
        loader,
        n_samples: int,
        device: str = "cpu",
    ) -> Dict[str, np.ndarray]:
        """Extract market observables from input batches without external data.

        Args:
            loader: DataLoader yielding (x, y, ...) tuples
            n_samples: max batches to process
            device: unused (kept for API symmetry)
        Returns:
            Dict with keys 'realized_vol_mean', 'bid_ask_imbalance',
            'cross_asset_corr_mean', each [M] (one scalar per batch).
        """
        vols, spreads, corrs = [], [], []
        for i, batch in enumerate(loader):
            if i >= n_samples:
                break
            x = batch[0].float()   # [B, T, N, F]
            y = batch[1].float()   # [B, N, N]

            # Realized vol: std of mid-price returns over time window, per sample
            vol_per_sample = x[:, :, :, 0].std(dim=1).mean(dim=-1)  # [B]
            vols.extend(vol_per_sample.tolist())

            # Bid-ask imbalance: |bestOfferSize - bestBidSize|, per sample
            if x.shape[-1] >= 3:
                spread_per_sample = (x[:, :, :, 2] - x[:, :, :, 1]).abs().mean(dim=(1, 2))  # [B]
            else:
                spread_per_sample = torch.zeros(x.shape[0])
            spreads.extend(spread_per_sample.tolist())

            # Mean off-diagonal correlation in target Y, per sample
            n = y.shape[1]
            mask = ~torch.eye(n, dtype=torch.bool)
            corr_per_sample = y[:, mask].mean(dim=-1)  # [B]
            corrs.extend(corr_per_sample.tolist())

        return {
            "realized_vol_mean": np.array(vols),
            "bid_ask_imbalance": np.array(spreads),
            "cross_asset_corr_mean": np.array(corrs),
        }

    def neuron_causal_impact(
        self,
        sae: "SparseAutoencoder",
        model,
        z_row_data: np.ndarray,
        neuron_indices: List[int],
        batch_size: int = 32,
        device: str = "cpu",
    ) -> np.ndarray:
        """Measure causal impact of each neuron on the predicted correlation matrix.

        For each neuron k, sets f_k = 0 in the SAE activations, decodes back to Z,
        completes the model forward pass, and computes mean |ΔC|.

        Args:
            sae: trained SparseAutoencoder
            model: GraphTransformer with complete_from_row_out()
            z_row_data: [M, N, N, D] captured Z activations (row_transformer output)
            neuron_indices: list of neuron indices to ablate
            batch_size: samples to process per chunk
            device: torch device string
        Returns:
            impacts:      [len(neuron_indices), N, N] mean |ΔC| per neuron per asset pair
            c_base_accum: [N, N] mean baseline prediction (pred_y), no ablation
            c_after_accum:[len(neuron_indices), N, N] mean prediction after silencing
                          each neuron (y_after)
        """
        sae.eval()
        model.eval()
        m, n1, n2, d = z_row_data.shape
        n = n1
        n_neurons = len(neuron_indices)
        impacts = np.zeros((n_neurons, n, n), dtype=np.float32)
        c_base_accum = np.zeros((n, n), dtype=np.float32)
        c_after_accum = np.zeros((n_neurons, n, n), dtype=np.float32)
        n_batches = 0

        with torch.no_grad():
            for start in range(0, m, batch_size):
                z_batch_np = z_row_data[start: start + batch_size]  # [B, N, N, D]
                b = z_batch_np.shape[0]
                z_batch = torch.tensor(z_batch_np, dtype=torch.float32, device=device)

                # Baseline: complete model from Z_row (no SAE, no ablation)
                z_row_flat = z_batch.reshape(b * n, n, d)
                C_base = model.complete_from_row_out(z_row_flat).cpu().numpy()  # [B, N, N]
                c_base_accum += C_base.mean(axis=0)
                n_batches += 1

                # SAE encode all tokens
                z_flat = z_batch.reshape(b * n * n, d)
                _, f, _ = sae(z_flat)  # f: [B*N*N, d_hidden]

                for ki, k in enumerate(neuron_indices):
                    f_abl = f.clone()
                    f_abl[:, k] = 0.0
                    z_hat = sae.decode(f_abl)  # [B*N*N, D] (raw Z space, incl. b_dec)
                    z_hat_flat = z_hat.reshape(b * n, n, d)
                    C_abl = model.complete_from_row_out(z_hat_flat).cpu().numpy()  # [B, N, N]
                    impacts[ki] += np.abs(C_base - C_abl).mean(axis=0)  # [N, N]
                    c_after_accum[ki] += C_abl.mean(axis=0)             # [N, N]

        if n_batches > 0:
            impacts /= n_batches
            c_base_accum /= n_batches
            c_after_accum /= n_batches

        return impacts, c_base_accum, c_after_accum

    def silence_neurons(
        self,
        sae: "SparseAutoencoder",
        model,
        z_row_data: np.ndarray,
        neuron_indices: List[int],
        batch_size: int = 32,
        device: str = "cpu",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Silence a *group* of SAE neurons simultaneously and measure the effect on C.

        Unlike ``neuron_causal_impact`` (which ablates one neuron at a time), every
        neuron in ``neuron_indices`` is set to 0 within the same forward pass. This
        answers "what does the prediction look like once these neurons are removed?"
        rather than "how much does each neuron matter on its own?".

        Args:
            sae: trained SparseAutoencoder
            model: GraphTransformer with complete_from_row_out()
            z_row_data: [M, N, N, D] captured Z activations (row_transformer output)
            neuron_indices: neuron indices to silence together
            batch_size: samples to process per chunk
            device: torch device string
        Returns:
            mean_c_base:  [N, N] mean baseline prediction (pred_y)
            mean_c_after: [N, N] mean prediction after silencing the group (y_after)
            mean_delta:   [N, N] mean signed change  y_after − pred_y  (delta_y)
        """
        sae.eval()
        model.eval()
        m, n1, n2, d = z_row_data.shape
        n = n1
        neurons = [int(k) for k in neuron_indices]
        c_base_accum = np.zeros((n, n), dtype=np.float32)
        c_after_accum = np.zeros((n, n), dtype=np.float32)
        delta_accum = np.zeros((n, n), dtype=np.float32)
        n_batches = 0

        with torch.no_grad():
            for start in range(0, m, batch_size):
                z_batch_np = z_row_data[start: start + batch_size]  # [B, N, N, D]
                b = z_batch_np.shape[0]
                z_batch = torch.tensor(z_batch_np, dtype=torch.float32, device=device)

                # Baseline prediction (pred_y)
                z_row_flat = z_batch.reshape(b * n, n, d)
                C_base = model.complete_from_row_out(z_row_flat).cpu().numpy()  # [B, N, N]

                # Silence the whole group at once, decode, re-run (y_after)
                z_flat = z_batch.reshape(b * n * n, d)
                _, f, _ = sae(z_flat)
                f_abl = f.clone()
                f_abl[:, neurons] = 0.0
                z_hat = sae.decode(f_abl)
                z_hat_flat = z_hat.reshape(b * n, n, d)
                C_after = model.complete_from_row_out(z_hat_flat).cpu().numpy()  # [B, N, N]

                c_base_accum += C_base.mean(axis=0)
                c_after_accum += C_after.mean(axis=0)
                delta_accum += (C_after - C_base).mean(axis=0)
                n_batches += 1

        if n_batches > 0:
            c_base_accum /= n_batches
            c_after_accum /= n_batches
            delta_accum /= n_batches

        return c_base_accum, c_after_accum, delta_accum

    def plot_silenced_neurons(
        self,
        neuron_indices: List[int],
        asset_names: List[str],
        out_dir: Path,
        mean_y: np.ndarray,
        mean_c_base: np.ndarray,
        mean_c_after: np.ndarray,
        mean_delta: Optional[np.ndarray] = None,
    ) -> Path:
        """Four-panel comparison for a group of silenced neurons.

        Panels, in order: [hy_true_y | pred_y | y_after | delta_y].

        Args:
            neuron_indices: neurons that were silenced together (for title / filename)
            asset_names:  [N] asset labels
            out_dir:      output directory
            mean_y:       [N, N] mean target correlation (hy_true_y)
            mean_c_base:  [N, N] mean baseline prediction (pred_y)
            mean_c_after: [N, N] mean prediction after silencing (y_after)
            mean_delta:   [N, N] signed change y_after − pred_y (delta_y); computed
                          from the two predictions when omitted
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        n = mean_c_base.shape[0]
        names = asset_names[:n]
        if mean_delta is None:
            mean_delta = mean_c_after - mean_c_base
        dmax = float(np.abs(mean_delta).max()) or 1e-8

        def _label_ax(ax, mat, cmap, vmin, vmax, title, cbar_label):
            im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
            plt.colorbar(im, ax=ax, label=cbar_label, fraction=0.046, pad=0.04)
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(names, rotation=45, ha="right", fontsize=5)
            ax.set_yticklabels(names, fontsize=5)
            ax.set_title(title, fontsize=8)

        fig, axes = plt.subplots(1, 4, figsize=(max(24, n * 2.1), max(6, n * 0.55)))
        _label_ax(axes[0], mean_y, "RdBu", -1, 1,
                  "hy_true_y (mean true corr)", "Correlation")
        _label_ax(axes[1], mean_c_base, "RdBu", -1, 1,
                  "pred_y (baseline prediction)", "Correlation")
        _label_ax(axes[2], mean_c_after, "RdBu", -1, 1,
                  "y_after (after silencing)", "Correlation")
        _label_ax(axes[3], mean_delta, "RdBu", -dmax, dmax,
                  "delta_y (y_after − pred_y)", "ΔY")

        silenced = ", ".join(f"#{k}" for k in neuron_indices)
        fig.suptitle(f"Silenced neurons [{silenced}] — effect on predicted C", fontsize=10)
        plt.tight_layout()
        tag = "_".join(str(k) for k in neuron_indices)
        save_path = out_dir / f"silenced_neurons_{tag}.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return save_path

    def plot_neuron_causal_impact(
        self,
        impacts: np.ndarray,
        neuron_indices: List[int],
        asset_names: List[str],
        out_dir: Path,
        mean_y: Optional[np.ndarray] = None,
        mean_c_base: Optional[np.ndarray] = None,
        mean_c_after: Optional[np.ndarray] = None,
    ) -> None:
        """Save per-neuron causal impact heatmaps and a ranking bar chart.

        If mean_y, mean_c_base and mean_c_after are provided, each heatmap shows
        four panels in order [True Y | Pred Y | Y after | ΔY] for direct comparison.

        Args:
            impacts:      [n_neurons, N, N] from neuron_causal_impact()
            neuron_indices: neuron IDs (for file names / labels)
            asset_names:  [N] asset labels
            out_dir:      output directory
            mean_y:       [N, N] mean target correlation, hy_true_y (optional)
            mean_c_base:  [N, N] mean model prediction without ablation, pred_y (optional)
            mean_c_after: [n_neurons, N, N] mean prediction after silencing each
                          neuron, y_after (optional)
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        n = impacts.shape[1]
        names = asset_names[:n]
        show_comparison = (
            mean_y is not None and mean_c_base is not None and mean_c_after is not None
        )

        def _label_ax(ax, mat, cmap, vmin, vmax, title, cbar_label):
            im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
            plt.colorbar(im, ax=ax, label=cbar_label, fraction=0.046, pad=0.04)
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(names, rotation=45, ha="right", fontsize=5)
            ax.set_yticklabels(names, fontsize=5)
            ax.set_title(title, fontsize=8)

        for ki, k in enumerate(neuron_indices):
            if show_comparison:
                delta = mean_c_after[ki] - mean_c_base          # signed ΔY = y_after - pred_y
                dmax = float(np.abs(delta).max()) or 1e-8
                fig, axes = plt.subplots(1, 4, figsize=(max(24, n * 2.1), max(6, n * 0.55)))
                _label_ax(axes[0], mean_y, "RdBu", -1, 1,
                          "hy_true_y (mean true corr)", "Correlation")
                _label_ax(axes[1], mean_c_base, "RdBu", -1, 1,
                          "pred_y (baseline prediction)", "Correlation")
                _label_ax(axes[2], mean_c_after[ki], "RdBu", -1, 1,
                          f"y_after (silenced #{k})", "Correlation")
                _label_ax(axes[3], delta, "RdBu", -dmax, dmax,
                          f"delta_y (y_after − pred_y)", "ΔY")
                fig.suptitle(f"Neuron #{k} Causal Impact Analysis", fontsize=10)
            else:
                fig, ax = plt.subplots(figsize=(max(6, n * 0.55), max(5, n * 0.5)))
                _label_ax(ax, impacts[ki], "hot", 0, None,
                          f"Neuron {k}: Causal Impact on Correlation Matrix", "Mean |ΔC|")

            plt.tight_layout()
            fig.savefig(out_dir / f"neuron_{k}_causal_impact.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

        # Ranking bar chart: total |ΔC| per neuron
        total_impact = impacts.sum(axis=(1, 2))
        order = np.argsort(total_impact)[::-1]
        labels = [f"#{neuron_indices[i]}" for i in order]

        fig, ax = plt.subplots(figsize=(max(10, len(neuron_indices) * 0.6), 4))
        ax.bar(range(len(neuron_indices)), total_impact[order], color="steelblue")
        ax.set_xticks(range(len(neuron_indices)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_ylabel("Total |ΔC| (sum over asset pairs)")
        ax.set_title("Neuron Causal Impact Ranking")
        plt.tight_layout()
        fig.savefig(out_dir / "neuron_causal_impact_ranking.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
