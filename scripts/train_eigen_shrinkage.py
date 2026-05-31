"""Train a learned eigenvalue-shrinkage model on exported covariance spectra.

Consumes the .npz produced by ``export_cov_pairs.py`` (per-window predicted
eigenvalues ``lam_pred`` and the oracle target ``xi_oracle``) and trains an
``EigenShrinkageNet`` to map the predicted spectrum onto the oracle spectrum.

Training data is augmented (the core idea) so the net generalises beyond the
limited number of real windows:

  * Wishart synthetic — draw a population spectrum, rotate it by a random
    orthogonal matrix, sample T Gaussian observations, take the sample-covariance
    eigenvalues as the INPUT and the oracle projection onto the sample
    eigenvectors as the TARGET. Reproduces the exact finite-sample estimation
    noise that nonlinear shrinkage is designed to undo.
  * Real-pair jitter — multiply real ``lam_pred`` by exp(N(0,σ)); target stays
    the real ``xi_oracle``. Robustness + anchors the identity map near the truth.

At the end it benchmarks the learned net (eval log-MSE on the spectrum, and — when
full matrices were exported — reconstructed-covariance Frobenius / QLIKE) against
no-cleaning, Ledoit-Wolf linear shrinkage, and QIS, reusing the helpers in
``diagnose_cov_health.py``.
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from artic_lake.models import EigenShrinkageNet, apply_eigen_shrinkage
from artic_lake.config.constants import DEFAULT_OUTPUT_DIR, DEFAULT_CHECKPOINT_DIR
from diagnose_cov_health import _lw_analytic_alpha, fix_clip_qis  # reuse benchmarks

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Augmentation
# ──────────────────────────────────────────────────────────────────────────────

def _random_orthogonal(n: int, rng: np.random.Generator) -> np.ndarray:
    A = rng.standard_normal((n, n))
    Q, R = np.linalg.qr(A)
    # Fix sign ambiguity so Q is Haar-distributed.
    Q *= np.sign(np.diag(R))
    return Q


def make_wishart_pairs(
    n: int,
    n_assets: int,
    T_range: tuple,
    spectrum_pool: np.ndarray,
    rng: np.random.Generator,
) -> tuple:
    """Generate synthetic (input λ_sample, target ξ_oracle) pairs via Wishart noise.

    Args:
        n: number of pairs.
        n_assets: matrix dimension.
        T_range: (T_min, T_max) inclusive sample-count range.
        spectrum_pool: (M, n_assets) pool of plausible population spectra to draw
            and perturb (e.g. the empirical oracle spectra).
        rng: numpy Generator.
    Returns:
        (inputs, targets) each (n, n_assets), eigenvalues sorted DESCENDING.
    """
    inputs = np.empty((n, n_assets), dtype=np.float32)
    targets = np.empty((n, n_assets), dtype=np.float32)
    M = spectrum_pool.shape[0]

    for i in range(n):
        # Population spectrum: a perturbed draw from the empirical pool.
        lam_pop = spectrum_pool[rng.integers(M)].astype(np.float64).copy()
        lam_pop *= np.exp(rng.normal(0.0, 0.3, size=n_assets))   # multiplicative jitter
        lam_pop = np.maximum(lam_pop, 1e-12)

        # Population covariance with a random eigenbasis.
        Q_pop = _random_orthogonal(n_assets, rng)
        Sigma_pop = (Q_pop * lam_pop) @ Q_pop.T

        # Draw T Gaussian samples → sample covariance.
        T = int(rng.integers(T_range[0], T_range[1] + 1))
        L = np.linalg.cholesky(Sigma_pop + 1e-12 * np.eye(n_assets))
        Xs = rng.standard_normal((T, n_assets)) @ L.T
        S = np.cov(Xs, rowvar=False, bias=True)

        lam_s, Q_s = np.linalg.eigh(S)               # ascending
        # Oracle projection onto SAMPLE eigenvectors: ξ_i = q_iᵀ Σ_pop q_i
        xi = np.einsum("ji,jk,ki->i", Q_s, Sigma_pop, Q_s)

        # store descending
        inputs[i] = np.maximum(lam_s[::-1], 1e-12)
        targets[i] = np.maximum(xi[::-1], 1e-12)

    return inputs, targets


def make_jitter_pairs(lam_pred: np.ndarray, xi: np.ndarray, sigma: float,
                      rng: np.random.Generator) -> tuple:
    """Multiplicative log-noise on real predicted spectra; target unchanged."""
    noise = np.exp(rng.normal(0.0, sigma, size=lam_pred.shape)).astype(np.float32)
    return np.maximum(lam_pred * noise, 1e-12).astype(np.float32), xi.astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# Loss / eval
# ──────────────────────────────────────────────────────────────────────────────

def log_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean((torch.log(pred.clamp_min(1e-12)) - torch.log(target.clamp_min(1e-12))) ** 2)


def _to_desc(arr: np.ndarray) -> np.ndarray:
    """Sort each row descending (export gives ascending eigvals)."""
    return np.sort(arr, axis=1)[:, ::-1].copy()


def benchmark(data: dict, model: EigenShrinkageNet, device: str) -> dict:
    """Report eval log-MSE on the spectrum for every estimator + cov metrics."""
    test = data["split"] == 1
    lam_pred = _to_desc(data["lam_pred"][test])      # descending
    xi = _to_desc(data["xi_oracle"][test])

    results = {}

    # (a) no cleaning — predicted eigenvalues themselves.
    results["raw"] = float(np.mean((np.log(np.maximum(lam_pred, 1e-12)) -
                                    np.log(np.maximum(xi, 1e-12))) ** 2))

    # (d) learned net.
    model.eval()
    with torch.no_grad():
        lam_clean = model(torch.tensor(lam_pred, device=device)).cpu().numpy()
    results["learned"] = float(np.mean((np.log(np.maximum(lam_clean, 1e-12)) -
                                        np.log(np.maximum(xi, 1e-12))) ** 2))

    # (b)/(c) analytic shrinkage benchmarks need full matrices.
    if "Sigma_pred" in data and "Sigma_target" in data:
        Sp = data["Sigma_pred"][test]
        St = data["Sigma_target"][test]
        lw_errs, qis_errs, learn_frob, raw_frob = [], [], [], []
        for k in range(Sp.shape[0]):
            cov = 0.5 * (Sp[k] + Sp[k].T)
            n = cov.shape[0]
            # Ledoit-Wolf linear shrinkage toward μI.
            a = _lw_analytic_alpha(cov)
            mu = np.trace(cov) / n
            lw = (1 - a) * cov + a * mu * np.eye(n)
            lw_errs.append(np.linalg.norm(lw - St[k]))
            # QIS nonlinear shrinkage.
            qis_errs.append(np.linalg.norm(fix_clip_qis(cov) - St[k]))
            raw_frob.append(np.linalg.norm(cov - St[k]))
        with torch.no_grad():
            clean = apply_eigen_shrinkage(torch.tensor(Sp, device=device).float(), model).cpu().numpy()
        for k in range(Sp.shape[0]):
            learn_frob.append(np.linalg.norm(clean[k] - St[k]))
        results["frob_raw"] = float(np.mean(raw_frob))
        results["frob_lw"] = float(np.mean(lw_errs))
        results["frob_qis"] = float(np.mean(qis_errs))
        results["frob_learned"] = float(np.mean(learn_frob))

    return results


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")

    data = dict(np.load(args.pairs))
    n_eig = data["lam_pred"].shape[1]
    train_mask = data["split"] == 0
    logger.info(f"Loaded {data['lam_pred'].shape[0]} pairs (n_eig={n_eig}); "
                f"train={int(train_mask.sum())} test={int((~train_mask).sum())}")

    # Real training pairs (descending order).
    lam_tr = _to_desc(data["lam_pred"][train_mask])
    xi_tr = _to_desc(data["xi_oracle"][train_mask])
    n_real = lam_tr.shape[0]

    inputs = [lam_tr]
    targets = [xi_tr]

    # Augmentation: jitter on real pairs.
    if args.aug_jitter_frac > 0:
        n_j = int(args.aug_jitter_frac * n_real)
        idx = rng.integers(0, n_real, size=n_j)
        ji, jt = make_jitter_pairs(lam_tr[idx], xi_tr[idx], args.jitter_sigma, rng)
        inputs.append(ji); targets.append(jt)
        logger.info(f"  + {n_j} jitter pairs (σ={args.jitter_sigma})")

    # Augmentation: synthetic Wishart pairs (population spectra drawn from oracle pool).
    if args.aug_wishart_frac > 0:
        n_w = int(args.aug_wishart_frac * n_real)
        pool = _to_desc(data["xi_oracle"][train_mask])
        wi, wt = make_wishart_pairs(n_w, n_eig, tuple(args.T_range), pool, rng)
        inputs.append(wi); targets.append(wt)
        logger.info(f"  + {n_w} Wishart pairs (T∈{tuple(args.T_range)})")

    X = torch.tensor(np.concatenate(inputs, axis=0), dtype=torch.float32, device=device)
    Yt = torch.tensor(np.concatenate(targets, axis=0), dtype=torch.float32, device=device)
    logger.info(f"Total training pairs: {X.shape[0]}")

    model = EigenShrinkageNet(
        n_eig=n_eig, hidden=args.hidden, mode=args.mode,
        preserve_trace=args.preserve_trace,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    n = X.shape[0]
    best_eval = float("inf")
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"eigen_shrinkage_{args.mode}.pt"

    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        epoch_loss = 0.0
        for s in range(0, n, args.batch_size):
            b = perm[s:s + args.batch_size]
            opt.zero_grad()
            loss = log_mse(model(X[b]), Yt[b])
            loss.backward()
            opt.step()
            epoch_loss += loss.item() * b.numel()
        epoch_loss /= n

        bench = benchmark(data, model, device)
        eval_metric = bench["learned"]
        if eval_metric < best_eval:
            best_eval = eval_metric
            torch.save({"model_state_dict": model.state_dict(),
                        "config": model.get_config()}, ckpt_path)
        logger.info(
            f"Epoch {epoch+1}/{args.epochs} train_logMSE={epoch_loss:.5f} "
            f"eval_logMSE(learned)={bench['learned']:.5f} (raw={bench['raw']:.5f})"
        )

    logger.info(f"Best eval log-MSE: {best_eval:.5f} → {ckpt_path}")
    final = benchmark(data, model, device)
    logger.info("=== Final benchmark (test split) ===")
    logger.info(f"  spectrum log-MSE  raw={final['raw']:.5f}  learned={final['learned']:.5f}")
    if "frob_raw" in final:
        logger.info(
            f"  cov Frobenius     raw={final['frob_raw']:.4e}  lw={final['frob_lw']:.4e}  "
            f"qis={final['frob_qis']:.4e}  learned={final['frob_learned']:.4e}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train learned eigenvalue shrinkage")
    parser.add_argument("--pairs", type=str, default=str(Path(DEFAULT_OUTPUT_DIR) / "cov_pairs.npz"))
    parser.add_argument("--mode", type=str, default="mlp", choices=["mlp", "lstm"])
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--preserve_trace", action="store_true", default=False)
    parser.add_argument("--aug_wishart_frac", type=float, default=2.0,
                        help="Wishart synthetic pairs as a fraction of #real-train pairs.")
    parser.add_argument("--aug_jitter_frac", type=float, default=1.0,
                        help="Jittered real pairs as a fraction of #real-train pairs.")
    parser.add_argument("--jitter_sigma", type=float, default=0.1)
    parser.add_argument("--T_range", type=int, nargs=2, default=[40, 400],
                        help="Sample-count range for Wishart synthetic generation.")
    parser.add_argument("--checkpoint_dir", type=str, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    main(args)
