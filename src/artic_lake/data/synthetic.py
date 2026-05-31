"""Synthetic data generator for pretraining the joint correlation/variance model.

Motivation
----------
The real pipeline (``DataProcessor`` + ``HayashiYoshidaEstimator``) has to *estimate*
the latent covariance from noisy asynchronous ticks, so the supervision target is
itself an estimate. For pretraining we flip the problem on its head: we *define* a
ground-truth, slowly time-varying covariance structure ``Σ_mix(t)``, draw return
windows from it (adding observation noise to the inputs), and hand the model the
**true** correlation / volatility as the label. No HY estimator is needed because
we know exactly how the data was generated.

The model can then be warm-started on this clean signal and fine-tuned on the real
Arrow data via ``scripts/train.py --checkpoint_path <pretrained.pt>``.

Format compatibility
---------------------
Each yielded sample matches ``StreamingCorrelationDataset`` exactly:

    (x, y, v, p_start, p_end)

  x        (window_size, n_mixed, n_features)  float32   model input (HY/mixed space)
  y        (n_outright, n_outright)            float32   TRUE correlation (outright space)
  v        (n_outright,)                       float32   TRUE per-asset volatility
  p_start  (n_outright,)                       float32   nominal start prices (unused by loss)
  p_end    (n_outright,)                       float32   nominal end prices   (unused by loss)

Channel 0 of ``x`` follows the production convention
``ch0 = bps_return / (FEATURE_RETURN_SCALE * 100)`` so the model's
``_compute_hist_std_raw`` recovers bps returns by multiplying back by 100. The
remaining microstructure channels carry only low-variance noise (no signal), so
the model learns to read the correlation/vol structure from ch0 — exactly the
inductive bias it needs on real data.
"""

from __future__ import annotations

import logging
from typing import Iterator, Tuple, Callable

import numpy as np
import torch
from torch.utils.data import IterableDataset, DataLoader

from artic_lake.data.curated_assets import OUTRIGHT_ASSETS, MIXED_ASSETS
from artic_lake.data.reconstruction import build_reconstruction_matrix
from artic_lake.data.constants import FEATURE_RETURN_SCALE

logger = logging.getLogger(__name__)

# ch0 storage scale: processor writes arr_mid (bps return) / (FEATURE_RETURN_SCALE*100).
_CH0_SCALE = FEATURE_RETURN_SCALE * 100.0


def _cov_to_corr(cov: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.clip(np.diag(cov), 1e-12, None))
    corr = cov / np.outer(d, d)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    return corr


class SyntheticCovGenerator:
    """Generates return windows from a smoothly time-varying mixed-space covariance.

    The covariance is built from a factor model whose factor gains and per-asset
    volatilities oscillate with the trajectory parameter ``phase ∈ [0, 1]`` (the
    synthetic "time axis"). This makes both the correlation structure *and* the
    volatilities drift over time, which is exactly what the model must learn to
    track from the windowed returns alone (``phase`` is never shown to the model).

    Factor structure (per mixed asset ``{metal}_{prefix}{suffix}``):
      * one global market factor — couples all metals,
      * one factor per metal     — couples that metal's legs,
      * idiosyncratic diagonal   — guarantees positive-definiteness.

    Calendar-spread legs (``MAR-3M`` / ``DEC-3M``) get small loadings and small
    volatility, so the reconstructed outright ``MAR = 3M + spread`` stays tightly
    correlated with ``3M`` — mirroring the real LME term structure.
    """

    def __init__(
        self,
        n_features: int = 6,
        window_size: int = 256,
        vol_outright: float = 8.0,   # base per-bar volatility of outright legs (bps)
        vol_spread: float = 2.0,     # base per-bar volatility of spread legs (bps)
        obs_noise: float = 0.15,     # fraction of input return std added as observation noise
        seed: int = 0,
    ):
        self.mixed_assets = list(MIXED_ASSETS)
        self.outright_assets = list(OUTRIGHT_ASSETS)
        self.n_mixed = len(self.mixed_assets)
        self.n_out = len(self.outright_assets)
        self.M = build_reconstruction_matrix(self.mixed_assets, self.outright_assets)

        self.n_features = n_features
        self.window_size = window_size
        self.obs_noise = obs_noise

        # --- per-asset static descriptors (metal id, spread flag, base vol) ---
        metals = sorted({a.rpartition("_")[0] for a in self.mixed_assets})
        self.metal_to_id = {m: i for i, m in enumerate(metals)}
        self.n_metal_factors = len(metals)

        metal_id = np.zeros(self.n_mixed, dtype=np.int64)
        is_spread = np.zeros(self.n_mixed, dtype=bool)
        base_vol = np.zeros(self.n_mixed, dtype=np.float64)
        for i, a in enumerate(self.mixed_assets):
            metal_name = a.rpartition("_")[0]
            metal_id[i] = self.metal_to_id[metal_name]
            is_spread[i] = "-" in a.rpartition("_")[2]
            base_vol[i] = vol_spread if is_spread[i] else vol_outright
        self.metal_id = metal_id
        self.is_spread = is_spread
        self.base_vol = base_vol

        # static loadings: spreads load weakly on both global and metal factors
        self.global_load = np.where(is_spread, 0.15, 0.65)
        self.metal_load = np.where(is_spread, 0.35, 0.75)
        self.idio = np.where(is_spread, 0.50, 0.25)  # idiosyncratic std on the corr scale

        # per-trajectory random phases/frequencies so every generator instance
        # traces a different (but reproducible) covariance path.
        rng = np.random.default_rng(seed)
        self.f_global = rng.uniform(0.5, 1.5)
        self.phi_global = rng.uniform(0, 2 * np.pi)
        self.f_metal = rng.uniform(0.5, 2.0, size=self.n_metal_factors)
        self.phi_metal = rng.uniform(0, 2 * np.pi, size=self.n_metal_factors)
        self.f_vol = rng.uniform(0.3, 1.2, size=self.n_mixed)
        self.phi_vol = rng.uniform(0, 2 * np.pi, size=self.n_mixed)

    # ------------------------------------------------------------------
    def covariance_at(self, phase: float) -> np.ndarray:
        """Ground-truth mixed-space covariance (n_mixed, n_mixed) at ``phase``."""
        two_pi = 2.0 * np.pi
        g_gain = 0.5 + 0.5 * np.sin(two_pi * self.f_global * phase + self.phi_global)
        m_gain = 0.5 + 0.5 * np.sin(two_pi * self.f_metal * phase + self.phi_metal)

        n_factors = 1 + self.n_metal_factors
        B = np.zeros((self.n_mixed, n_factors), dtype=np.float64)
        B[:, 0] = self.global_load * g_gain
        for i in range(self.n_mixed):
            B[i, 1 + self.metal_id[i]] = self.metal_load[i] * m_gain[self.metal_id[i]]

        corr_unnorm = B @ B.T + np.diag(self.idio ** 2)
        corr = _cov_to_corr(corr_unnorm)

        vol = self.base_vol * (
            1.0 + 0.3 * np.sin(two_pi * self.f_vol * phase + self.phi_vol)
        )
        cov = corr * np.outer(vol, vol)
        return cov

    # ------------------------------------------------------------------
    def _make_features(self, returns_bps: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Assemble the (window, n_mixed, n_features) input tensor.

        Only ch0 carries the return signal; the remaining microstructure channels
        are low-variance noise matching the scale the model's normaliser expects.
        """
        w, n = returns_bps.shape
        f = self.n_features
        x = np.zeros((w, n, f), dtype=np.float32)
        x[:, :, 0] = returns_bps / _CH0_SCALE
        if f >= 2:  # log(bestBidSize + 1)  → ÷20 in normaliser
            x[:, :, 1] = np.clip(rng.normal(5.0, 1.5, size=(w, n)), 0.0, 12.0)
        if f >= 3:  # log(bestOfferSize + 1)
            x[:, :, 2] = np.clip(rng.normal(5.0, 1.5, size=(w, n)), 0.0, 12.0)
        if f >= 4:  # OFI in [-1, 1]
            x[:, :, 3] = np.clip(rng.normal(0.0, 0.3, size=(w, n)), -1.0, 1.0)
        if f >= 5:  # relative spread (passthrough, calibrated O(1))
            x[:, :, 4] = rng.normal(0.0, 0.3, size=(w, n))
        if f >= 6:  # micro-price deviation (passthrough)
            x[:, :, 5] = rng.normal(0.0, 0.3, size=(w, n))
        for idx in range(6, f):  # per-level: [depth, depth, log_size, log_size]
            pos = (idx - 6) % 4
            if pos < 2:
                x[:, :, idx] = rng.normal(0.0, 0.3, size=(w, n))
            else:
                x[:, :, idx] = np.clip(rng.normal(5.0, 1.5, size=(w, n)), 0.0, 12.0)
        return x

    def sample(self, phase: float, rng: np.random.Generator) -> Tuple[np.ndarray, ...]:
        """Draw one (x, y, v, p_start, p_end) sample at trajectory point ``phase``."""
        cov_mix = self.covariance_at(phase)

        # Draw window_size correlated bps returns ~ N(0, cov_mix).
        L = np.linalg.cholesky(cov_mix + 1e-9 * np.eye(self.n_mixed))
        z = rng.standard_normal(size=(self.window_size, self.n_mixed))
        returns_bps = z @ L.T

        # Observation noise on the *inputs* only — labels stay the true structure.
        if self.obs_noise > 0:
            noise_std = self.obs_noise * np.sqrt(np.diag(cov_mix))
            returns_bps = returns_bps + rng.standard_normal(returns_bps.shape) * noise_std

        x = self._make_features(returns_bps, rng)

        # True outright covariance via the linear reconstruction map.
        cov_out = self.M @ cov_mix @ self.M.T
        y = _cov_to_corr(cov_out).astype(np.float32)
        v = np.sqrt(np.clip(np.diag(cov_out), 1e-12, None)).astype(np.float32)

        # Nominal prices (not consumed by the loss; kept for tuple compatibility).
        ret_out_bps = returns_bps @ self.M.T
        cum_pct = ret_out_bps.sum(axis=0) / 10000.0
        p_start = np.full(self.n_out, 100.0, dtype=np.float32)
        p_end = (p_start * (1.0 + cum_pct)).astype(np.float32)

        return x, y, v, p_start, p_end


class SyntheticCorrelationDataset(IterableDataset):
    """IterableDataset yielding ``n_samples`` synthetic windows per epoch.

    ``phase`` sweeps linearly across [0, 1] so each epoch traverses the full
    covariance trajectory; a fresh RNG per epoch means the return draws (and
    input noise) differ every pass, acting as data augmentation while the
    underlying ground-truth path is held fixed.
    """

    def __init__(self, generator: SyntheticCovGenerator, n_samples: int, base_seed: int = 0):
        super().__init__()
        self.generator = generator
        self.n_samples = n_samples
        self.base_seed = base_seed
        self._epoch = 0

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, ...]]:
        rng = np.random.default_rng(self.base_seed + self._epoch)
        self._epoch += 1
        for i in range(self.n_samples):
            phase = (i + 0.5) / self.n_samples
            x, y, v, ps, pe = self.generator.sample(phase, rng)
            yield (
                torch.from_numpy(x),
                torch.from_numpy(y),
                torch.from_numpy(v),
                torch.from_numpy(ps),
                torch.from_numpy(pe),
            )


def create_synthetic_dataloaders(
    n_features: int = 6,
    window_size: int = 256,
    n_train: int = 2048,
    n_val: int = 256,
    batch_size: int = 8,
    seed: int = 0,
    **gen_kwargs,
) -> Tuple[DataLoader, DataLoader]:
    """Build (train_loader, val_loader) over freshly generated synthetic data.

    Train and val share the same covariance trajectory but use disjoint RNG
    streams, so the model is validated on the same structure with unseen noise.
    """
    train_gen = SyntheticCovGenerator(
        n_features=n_features, window_size=window_size, seed=seed, **gen_kwargs
    )
    val_gen = SyntheticCovGenerator(
        n_features=n_features, window_size=window_size, seed=seed, **gen_kwargs
    )
    train_ds = SyntheticCorrelationDataset(train_gen, n_train, base_seed=1000 + seed)
    val_ds = SyntheticCorrelationDataset(val_gen, n_val, base_seed=9000 + seed)

    kw = dict(batch_size=batch_size, shuffle=False, num_workers=0)
    return DataLoader(train_ds, **kw), DataLoader(val_ds, **kw)
