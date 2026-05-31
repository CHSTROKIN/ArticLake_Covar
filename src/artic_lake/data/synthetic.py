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
``_compute_hist_std_raw`` recovers bps returns by multiplying back by 100.

The remaining microstructure channels are **not** independent noise: they are
generated from the same return and from each other through the structural
relationships that ``DataProcessor.compute_price_diffs`` encodes, and emitted in
the *stored* units the dataloader yields (i.e. already divided by the
``FEATURE_*_SCALE`` constants). Concretely:

  * order-flow imbalance (ch3) is correlated with the contemporaneous return,
  * bid/offer log-sizes (ch1/ch2) are split by OFI so OFI is exactly recoverable,
  * relative spread (ch4) widens with volatility,
  * micro-price deviation (ch5) = ½·rel_spread·OFI (≈ 1.25·ch3·ch4 in stored units),
  * per-level depth/size scale with the spread and the total L1 depth.

This way the model is pretrained on the *same* feature couplings it will see on
real Arrow data, instead of on spurious random inputs.
"""

from __future__ import annotations

import logging
from typing import Iterator, Tuple, Callable

import numpy as np
import torch
from torch.utils.data import IterableDataset, DataLoader

from artic_lake.data.curated_assets import OUTRIGHT_ASSETS, MIXED_ASSETS
from artic_lake.data.reconstruction import build_reconstruction_matrix
from artic_lake.data.constants import (
    FEATURE_RETURN_SCALE,
    FEATURE_SIZE_SCALE,
    FEATURE_SPREAD_SCALE,
    FEATURE_MICRO_SCALE,
)

logger = logging.getLogger(__name__)

# ch0 storage scale: processor writes arr_mid (bps return) / (FEATURE_RETURN_SCALE*100).
_CH0_SCALE = FEATURE_RETURN_SCALE * 100.0
# Stored micro_dev = micro_dev_raw / FEATURE_MICRO_SCALE, and rel_spread stored =
# rel_spread_raw / FEATURE_SPREAD_SCALE. The first-order identity
# micro_dev_raw = 0.5 * rel_spread_raw * OFI therefore becomes, in stored units,
#   ch5 = (0.5 * FEATURE_SPREAD_SCALE / FEATURE_MICRO_SCALE) * ch4 * ch3.
_MICRO_DEV_COEF = 0.5 * FEATURE_SPREAD_SCALE / FEATURE_MICRO_SCALE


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
    def _make_features(
        self, returns_bps: np.ndarray, sigma: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Assemble the (window, n_mixed, n_features) input tensor.

        Microstructure channels are generated coherently from the standardized
        return ``z = return_bps / sigma`` and from each other, in the *stored* units
        the dataloader yields (already divided by the ``FEATURE_*_SCALE`` constants),
        so the model sees the same couplings as on real Arrow data:

          ch0 return; ch3 OFI ~ return; ch1/ch2 sizes split by OFI; ch4 spread ~ vol;
          ch5 micro_dev = 1.25·ch3·ch4; per-level depth/size scale with spread & depth.
        """
        w, n = returns_bps.shape
        f = self.n_features
        x = np.zeros((w, n, f), dtype=np.float32)

        # Standardized return (drives the order flow); guard tiny sigma.
        z = returns_bps / np.maximum(sigma[None, :], 1e-8)

        x[:, :, 0] = returns_bps / _CH0_SCALE
        if f < 4:
            # No OFI channel requested — nothing else is structurally defined.
            if f >= 2:
                size = np.clip(rng.normal(150.0, 40.0, size=(w, n)), 1.0, None)
                x[:, :, 1] = np.log(size + 1.0) / FEATURE_SIZE_SCALE
            if f >= 3:
                size = np.clip(rng.normal(150.0, 40.0, size=(w, n)), 1.0, None)
                x[:, :, 2] = np.log(size + 1.0) / FEATURE_SIZE_SCALE
            return x

        # --- ch3: order-flow imbalance, correlated with the contemporaneous return.
        # corr(ofi, z) ≈ c_ofi / sqrt(c_ofi^2 + sigma_ofi^2) ≈ 0.5, std ≈ 0.3.
        c_ofi, sigma_ofi = 0.15, 0.25
        ofi = np.clip(c_ofi * z + sigma_ofi * rng.standard_normal((w, n)), -0.98, 0.98)
        x[:, :, 3] = ofi

        # --- ch4: relative bid-ask spread (stored). Strictly positive, wider for
        # high-vol assets and on large moves. Reference vol = mean base vol.
        vol_ratio = sigma / max(float(self.base_vol.mean()), 1e-8)
        spread_base = 0.25 * np.sqrt(np.clip(vol_ratio, 1e-3, None))[None, :]
        spread = spread_base * (1.0 + 0.5 * np.abs(z)) * np.exp(0.2 * rng.standard_normal((w, n)))
        spread = np.clip(spread, 1e-4, None)
        if f >= 5:
            x[:, :, 4] = spread

        # --- ch1/ch2: bid/offer log-sizes. Total raw depth D is lognormal and
        # thinner when the spread is wide; OFI splits it so ch3 is exactly
        # recoverable as (bb-bo)/(bb+bo), matching compute_price_diffs.
        spread_dev = (spread - spread.mean(axis=0, keepdims=True)) / (spread.std(axis=0, keepdims=True) + 1e-8)
        log_D = 5.7 - 0.25 * spread_dev + 0.4 * rng.standard_normal((w, n))
        D = np.exp(log_D)
        bb = np.maximum(D * (1.0 + ofi) / 2.0, 0.0)
        bo = np.maximum(D * (1.0 - ofi) / 2.0, 0.0)
        x[:, :, 1] = np.log(bb + 1.0) / FEATURE_SIZE_SCALE
        x[:, :, 2] = np.log(bo + 1.0) / FEATURE_SIZE_SCALE

        # --- ch5: micro-price deviation = ½·rel_spread·OFI (stored: 1.25·ch4·ch3).
        if f >= 6:
            x[:, :, 5] = _MICRO_DEV_COEF * spread * ofi + 1e-3 * rng.standard_normal((w, n))

        # --- per-level (k≥2): [log_bid_depth, log_offer_depth, log_bid_size, log_offer_size].
        # Depth gaps widen with the spread and with level; sizes grow with depth and
        # the total book, with a mild OFI-driven bid/offer asymmetry.
        for j, idx0 in enumerate(range(6, f, 4)):
            k = j + 2  # level number (2, 3, ...)
            depth_base = spread * (k - 1) * 0.5  # tie price gaps to the spread state
            bias = 0.1 * (k - 1) * ofi           # heavier side has tighter gaps
            if idx0 + 0 < f:
                x[:, :, idx0 + 0] = np.clip(
                    depth_base * (1.0 - bias) * np.exp(0.2 * rng.standard_normal((w, n))), 0.0, None
                )
            if idx0 + 1 < f:
                x[:, :, idx0 + 1] = np.clip(
                    depth_base * (1.0 + bias) * np.exp(0.2 * rng.standard_normal((w, n))), 0.0, None
                )
            level_depth = D * (1.0 + 0.3 * (k - 1))
            if idx0 + 2 < f:
                bsz_k = np.maximum(level_depth * (1.0 + ofi) / 2.0, 0.0)
                x[:, :, idx0 + 2] = np.log(bsz_k + 1.0) / FEATURE_SIZE_SCALE
            if idx0 + 3 < f:
                osz_k = np.maximum(level_depth * (1.0 - ofi) / 2.0, 0.0)
                x[:, :, idx0 + 3] = np.log(osz_k + 1.0) / FEATURE_SIZE_SCALE

        return x

    def sample(self, phase: float, rng: np.random.Generator) -> Tuple[np.ndarray, ...]:
        """Draw one (x, y, v, p_start, p_end) sample at trajectory point ``phase``."""
        cov_mix = self.covariance_at(phase)

        # Draw window_size correlated bps returns ~ N(0, cov_mix).
        L = np.linalg.cholesky(cov_mix + 1e-9 * np.eye(self.n_mixed))
        z = rng.standard_normal(size=(self.window_size, self.n_mixed))
        returns_bps = z @ L.T

        sigma = np.sqrt(np.clip(np.diag(cov_mix), 1e-12, None))

        # Observation noise on the *inputs* only — labels stay the true structure.
        if self.obs_noise > 0:
            returns_bps = returns_bps + rng.standard_normal(returns_bps.shape) * (self.obs_noise * sigma)

        x = self._make_features(returns_bps, sigma, rng)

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
