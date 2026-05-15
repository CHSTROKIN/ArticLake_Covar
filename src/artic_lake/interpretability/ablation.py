"""Module 2: Counterfactual spike ablation for measuring H_max sensitivity."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from pathlib import Path
from typing import List, Tuple


class AblationRunner:
    """
    Measures how much the 0.5 * H_max spike-sensitive query term shifts
    predicted correlations, stratified by market regime (spike vs. calm).
    """

    def run(
        self,
        model,
        loader,
        n_samples: int = 200,
        spike_percentile: float = 90.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        For each batch, compare normal vs. H_max-ablated correlation predictions.

        Returns:
            delta_spike: [K,  N, N] per-entry |ΔC| during spike samples
            delta_calm:  [K', N, N] per-entry |ΔC| during calm samples
        """
        model.eval()
        device = next(model.parameters()).device

        delta_spike, delta_calm = [], []
        hmax_norms = []
        raw_deltas = []

        with torch.no_grad():
            count = 0
            for batch in loader:
                if count >= n_samples:
                    break
                x = batch[0].to(device)

                C_normal = model(x)  # [B, N, N]

                Z_abl = model._encode_with_flags(x, ablate_hmax=True)
                C_ablated = model._decode(Z_abl)  # [B, N, N]

                delta = (C_normal - C_ablated).abs().cpu().numpy()  # [B, N, N]

                # H_max norm as spike proxy: recompute from time encoder output
                b, t_win, n, f = x.shape
                x_flat = x.permute(0, 2, 1, 3).reshape(b * n, t_win, f)
                H_all, _ = model.time_encoder(x_flat)
                H = H_all.reshape(b, n, t_win, model.d_model)
                H_max_val, _ = torch.max(H, dim=2)         # [B, N, D]
                hmax_norm = H_max_val.norm(dim=-1).mean(dim=-1)  # [B] scalar per sample

                raw_deltas.append(delta)
                hmax_norms.append(hmax_norm.cpu().numpy())
                count += 1

        if not raw_deltas:
            raise RuntimeError("No batches processed — loader may be empty.")

        all_deltas = np.concatenate(raw_deltas, axis=0)   # [M, N, N]
        all_norms = np.concatenate(hmax_norms, axis=0)    # [M]

        threshold = np.percentile(all_norms, spike_percentile)
        spike_mask = all_norms >= threshold

        delta_spike = all_deltas[spike_mask]
        delta_calm = all_deltas[~spike_mask]

        return delta_spike, delta_calm

    def mean_impact_matrix(self, delta_corrs: np.ndarray) -> np.ndarray:
        """Returns [N, N] mean |ΔC| across samples."""
        return delta_corrs.mean(axis=0)

    def plot_ablation_heatmap(
        self,
        impact_spike: np.ndarray,
        impact_calm: np.ndarray,
        asset_names: List[str],
        out_dir: Path,
    ) -> Path:
        """
        Side-by-side heatmap of mean spike-regime vs. calm-regime ablation impact.
        Saves spike_vs_calm_impact.png.
        """
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        n = impact_spike.shape[0]
        vmax = max(impact_spike.max(), impact_calm.max())

        fig, axes = plt.subplots(1, 2, figsize=(max(14, n * 0.7) * 2, max(7, n * 0.6)))

        for ax, data, title in zip(
            axes,
            [impact_spike, impact_calm],
            ["Spike regime (top 10% H_max)", "Calm regime"],
        ):
            im = ax.imshow(data, cmap="Reds", vmin=0, vmax=vmax, aspect="auto")
            plt.colorbar(im, ax=ax, label="Mean |ΔCorr|")
            ax.set_title(title, fontsize=10)
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            ax.set_xticklabels(asset_names, rotation=45, ha="right", fontsize=6)
            ax.set_yticklabels(asset_names, fontsize=6)
            for i in range(n):
                for j in range(n):
                    ax.text(j, i, f"{data[i,j]:.3f}", ha="center", va="center",
                            fontsize=4, color="white" if data[i, j] > vmax * 0.6 else "black")

        fig.suptitle("Ablation Impact: H_max Query Term Removed", fontsize=12)
        plt.tight_layout()
        save_path = out_dir / "spike_vs_calm_impact.png"
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return save_path

    def run_and_save(
        self,
        model,
        loader,
        asset_names: List[str],
        out_dir: Path,
        n_samples: int = 200,
        spike_percentile: float = 90.0,
    ) -> None:
        """Run ablation study and save impact heatmap."""
        abl_dir = Path(out_dir) / "ablation"
        abl_dir.mkdir(parents=True, exist_ok=True)

        print(f"[AblationRunner] Running ablation over {n_samples} batches...")
        delta_spike, delta_calm = self.run(model, loader, n_samples, spike_percentile)

        impact_spike = self.mean_impact_matrix(delta_spike)
        impact_calm = self.mean_impact_matrix(delta_calm)

        np.save(abl_dir / "impact_spike.npy", impact_spike)
        np.save(abl_dir / "impact_calm.npy", impact_calm)

        self.plot_ablation_heatmap(impact_spike, impact_calm, asset_names, abl_dir)
        print(f"[AblationRunner] Saved outputs to {abl_dir}")
        print(f"  Spike samples: {len(delta_spike)}, calm samples: {len(delta_calm)}")
        print(f"  Mean spike impact: {impact_spike.mean():.4f}, mean calm: {impact_calm.mean():.4f}")
