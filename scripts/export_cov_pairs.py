"""Export (predicted, target) covariance spectra from a trained GraphTransformerJoint.

For every window in the train + test splits this script reconstructs the model's
predicted covariance Σ_pred = diag(σ_pred)·R_pred·diag(σ_pred) (both σ_pred and
R_pred come from ``GraphTransformerJoint.forward_joint``) and the realized target
covariance Σ_target = diag(V)·Y·diag(V).

It then eigendecomposes Σ_pred (eigenvalues λ_pred, eigenvectors Q) and records the
*oracle* spectrum ξ_i = q_iᵀ Σ_target q_i — the target covariance projected onto the
predicted eigenvectors. This is the rotationally-invariant shrinkage target used to
train the learned eigenvalue-shrinkage model in ``train_eigen_shrinkage.py``.

Output: an .npz with per-sample arrays lam_pred / xi_oracle / lam_target / split
(and optionally the full Σ_pred / Σ_target matrices for downstream Frobenius/QLIKE).
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from artic_lake.models import GraphTransformerJoint
from artic_lake.data import (
    ArrowDataFetcher,
    DataProcessor,
    create_time_split_dataloaders,
    CacheManager,
    OUTRIGHT_ASSETS,
    MIXED_ASSETS,
)
from artic_lake.config.constants import (
    DEFAULT_ARROW_PATH,
    DEFAULT_BAR_SIZE_TRAIN,
    DEFAULT_OUTPUT_DIR,
    TRAIN_START,
    TRAIN_END,
    TRAIN_TEST_START,
    TRAIN_TEST_END,
    DEFAULT_N_METALS,
    DEFAULT_N_TENORS,
    DEFAULT_WINDOW_SIZE,
    DEFAULT_STRIDE,
    DEFAULT_BATCH_SIZE_TRAIN,
    DEFAULT_TARGET_HORIZON,
    DEFAULT_N_LEVEL,
    DEFAULT_CACHE_DIR,
    DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_JOINT,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def build_cov(sigma: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
    """Σ = diag(σ)·R·diag(σ) with diagonal pinned to σ².

    Mirrors FullCovGMVLoss (losses.py:664). sigma: (b, n), corr: (b, n, n).
    """
    cov = sigma.unsqueeze(2) * corr * sigma.unsqueeze(1)
    n = sigma.shape[-1]
    idx = torch.arange(n, device=sigma.device)
    cov[:, idx, idx] = sigma ** 2
    return cov


def load_joint_model(checkpoint_path: str, args, device: str) -> GraphTransformerJoint:
    """Rebuild GraphTransformerJoint from its checkpoint config, then load weights."""
    logger.info(f"Loading GraphTransformerJoint from {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt

    # Prefer the architecture config embedded by the trainer; fall back to CLI args.
    cfg = {}
    if isinstance(ckpt, dict):
        cfg = ckpt.get("config", {}).get("model_config", {}) or {}

    def pick(key, default):
        return cfg.get(key, default)

    # n_features is reliably recoverable from the LSTM input weight shape.
    n_features = pick("n_features", None)
    if n_features is None and "time_encoder.weight_ih_l0" in state_dict:
        n_features = state_dict["time_encoder.weight_ih_l0"].shape[1]
    n_features = n_features or 4

    model = GraphTransformerJoint(
        n_metals=pick("n_metals", args.n_metals),
        n_tenors=pick("n_tenors", args.n_tenors),
        window_size=pick("window_size", args.window_size),
        d_model=pick("d_model", 64),
        n_head=pick("n_head", 4),
        l_max=pick("l_max", 60),
        n_features=n_features,
        device=device,
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def collect_split(model, loader, split_id: int, device: str, save_matrices: bool):
    """Run a dataloader through the model, return list of per-sample dicts."""
    rows = []
    for batch in loader:
        X, Y, V = batch[0], batch[1], batch[2]
        X, Y, V = X.to(device), Y.to(device), V.to(device)

        corr_pred, vol_pred = model.forward_joint(X)  # model has n_features → pass 4D directly

        Sigma_pred = build_cov(vol_pred, corr_pred)
        Sigma_target = build_cov(V, Y)

        lam_pred, Q = torch.linalg.eigh(Sigma_pred)          # ascending; (b,n), (b,n,n)
        lam_target = torch.linalg.eigvalsh(Sigma_target)     # (b, n)

        # Oracle spectrum ξ_i = q_iᵀ Σ_target q_i = diag(Qᵀ Σ_target Q)
        M = Q.transpose(-1, -2) @ Sigma_target @ Q           # (b, n, n)
        xi = torch.diagonal(M, dim1=-2, dim2=-1)             # (b, n)

        b = X.shape[0]
        for i in range(b):
            row = {
                "lam_pred": lam_pred[i].cpu().numpy().astype(np.float32),
                "xi_oracle": xi[i].cpu().numpy().astype(np.float32),
                "lam_target": lam_target[i].cpu().numpy().astype(np.float32),
                "split": split_id,
            }
            if save_matrices:
                row["Sigma_pred"] = Sigma_pred[i].cpu().numpy().astype(np.float32)
                row["Sigma_target"] = Sigma_target[i].cpu().numpy().astype(np.float32)
            rows.append(row)
    return rows


def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    arrow_path = args.arrow_path
    if Path(arrow_path).is_dir():
        arrow_path = str(Path(arrow_path) / "*.arrow")

    fetcher = ArrowDataFetcher(data_path=arrow_path, max_tenors=args.n_tenors, n_levels=args.n_levels)
    processor = DataProcessor(
        bar_size=args.bar_size,
        window_size=args.window_size,
        stride=args.stride,
        target_horizon=args.target_size,
        n_levels=args.n_levels,
    )
    cache_manager = CacheManager(cache_dir=args.cache_dir or None, cache_enabled=not args.no_cache)

    outright_assets = list(OUTRIGHT_ASSETS)
    mixed_assets = list(MIXED_ASSETS)
    logger.info(f"Outright targets ({len(outright_assets)}), mixed inputs ({len(mixed_assets)})")

    train_loader, _, test_loader = create_time_split_dataloaders(
        fetcher=fetcher,
        processor=processor,
        cache_manager=cache_manager,
        mixed_assets=mixed_assets,
        outright_assets=outright_assets,
        train_start=args.train_start,
        train_end=args.train_end,
        test_start=args.test_start,
        test_end=args.test_end,
        n_splits=1,
        fold_idx=-1,
        batch_size=args.batch_size,
    )

    model = load_joint_model(args.checkpoint_path, args, device)

    logger.info("Collecting train split...")
    rows = collect_split(model, train_loader, split_id=0, device=device, save_matrices=args.save_matrices)
    logger.info(f"  train samples: {len(rows)}")
    logger.info("Collecting test split...")
    test_rows = collect_split(model, test_loader, split_id=1, device=device, save_matrices=args.save_matrices)
    logger.info(f"  test samples: {len(test_rows)}")
    rows.extend(test_rows)

    if not rows:
        raise RuntimeError("No samples collected — check date ranges / arrow path.")

    out = {
        "lam_pred": np.stack([r["lam_pred"] for r in rows]),
        "xi_oracle": np.stack([r["xi_oracle"] for r in rows]),
        "lam_target": np.stack([r["lam_target"] for r in rows]),
        "split": np.array([r["split"] for r in rows], dtype=np.int64),
    }
    if args.save_matrices:
        out["Sigma_pred"] = np.stack([r["Sigma_pred"] for r in rows])
        out["Sigma_target"] = np.stack([r["Sigma_target"] for r in rows])

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **out)
    logger.info(
        f"Saved {out['lam_pred'].shape[0]} pairs (n_eig={out['lam_pred'].shape[1]}) → {out_path}"
    )
    logger.info(
        f"  lam_pred range [{out['lam_pred'].min():.3e}, {out['lam_pred'].max():.3e}], "
        f"min>0: {bool((out['lam_pred'] > 0).all())}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export predicted/target covariance spectra")
    parser.add_argument("--checkpoint_path", type=str, default=DEFAULT_CHECKPOINT_GRAPH_TRANSFORMER_JOINT,
                        help="Path to a trained GraphTransformerJoint checkpoint.")
    parser.add_argument("--arrow_path", type=str, default=DEFAULT_ARROW_PATH)
    parser.add_argument("--bar_size", type=str, default=DEFAULT_BAR_SIZE_TRAIN)
    parser.add_argument("--n_levels", type=int, default=DEFAULT_N_LEVEL)
    parser.add_argument("--train_start", type=str, default=TRAIN_START)
    parser.add_argument("--train_end", type=str, default=TRAIN_END)
    parser.add_argument("--test_start", type=str, default=TRAIN_TEST_START)
    parser.add_argument("--test_end", type=str, default=TRAIN_TEST_END)
    parser.add_argument("--window_size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--target_size", type=int, default=DEFAULT_TARGET_HORIZON)
    parser.add_argument("--stride", type=int, default=DEFAULT_STRIDE)
    parser.add_argument("--n_metals", type=int, default=DEFAULT_N_METALS)
    parser.add_argument("--n_tenors", type=int, default=DEFAULT_N_TENORS)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE_TRAIN)
    parser.add_argument("--cache_dir", type=str, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--no_cache", action="store_true", default=False)
    parser.add_argument("--out", type=str, default=str(Path(DEFAULT_OUTPUT_DIR) / "cov_pairs.npz"))
    parser.add_argument("--save-matrices", dest="save_matrices", action="store_true", default=True,
                        help="Also store full Σ_pred / Σ_target (enables Frobenius/QLIKE eval).")
    parser.add_argument("--no-save-matrices", dest="save_matrices", action="store_false")

    args = parser.parse_args()
    main(args)
