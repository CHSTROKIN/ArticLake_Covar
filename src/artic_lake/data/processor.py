"""Data processor module with Hayashi-Yoshida correlation estimator."""

import pandas as pd
import numpy as np
from typing import Tuple, List, Iterator
import logging
from numba import njit, prange

from artic_lake.data.constants import (
    SYMBOL_MAP,
    CH0_INPUT_SCALE,
    FEATURE_SIZE_SCALE,
    RETURN_BPS_SCALE,
    FEATURE_SPREAD_SCALE,
    FEATURE_MICRO_SCALE,
    FEATURE_DEPTH_SCALE,
    build_anchor_map,
)
from artic_lake.data.reconstruction import build_reconstruction_matrix, reconstruct_outright_prices

logger = logging.getLogger(__name__)


@njit(parallel=True, fastmath=True)
def _compute_hy_matrix_numba(starts, ends, returns, lengths):
    n = starts.shape[0]
    cov_mat = np.zeros((n, n), dtype=np.float64)

    for i in prange(n):
        len_i = lengths[i]
        if len_i == 0:
            continue
            
        S_i = starts[i, :len_i]
        E_i = ends[i, :len_i]
        R_i = returns[i, :len_i]
        
        cov_mat[i, i] = np.sum(R_i ** 2)
        
        for j in range(i + 1, n):
            len_j = lengths[j]
            if len_j == 0:
                continue
                
            S_j = starts[j, :len_j]
            E_j = ends[j, :len_j]
            R_j = returns[j, :len_j]
            
            start_indices = np.searchsorted(E_j, S_i, side='right')
            end_indices = np.searchsorted(S_j, E_i, side='left')
            
            cov = 0.0
            for k in range(len_i):
                s_idx = start_indices[k]
                e_idx = end_indices[k]
                if s_idx < e_idx:
                    cov += R_i[k] * np.sum(R_j[s_idx:e_idx])
                    
            cov_mat[i, j] = cov
            cov_mat[j, i] = cov
            
    return cov_mat


class HayashiYoshidaEstimator:
    @staticmethod
    def compute_covariance_pandas(price_df: pd.DataFrame, assets: List[str], anchor_map: dict | None = None) -> np.ndarray:
        if not isinstance(price_df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame")

        n = len(assets)
        if price_df.empty or n < 2:
            return np.zeros((n, n), dtype=np.float64)

        if anchor_map is None:
            anchor_map = {}

        valid_series = []
        max_len = 0

        asset_names = price_df["asset_name"].values
        mid_prices = price_df["mid_price"].values
        times = price_df.index.values.astype(np.int64)

        # Pre-extract clean (time, price) for anchor lookups
        clean_series: dict = {}  # asset -> (clean_times, clean_prices)

        for col in assets:
            mask = asset_names == col
            prices = mid_prices[mask]
            times_masked = times[mask]

            is_spread = "-" in col
            if is_spread:
                valid_mask = ~np.isnan(prices)
            else:
                valid_mask = (prices > 0.0) & ~np.isnan(prices)

            clean_prices = prices[valid_mask]
            clean_times = times_masked[valid_mask]
            clean_series[col] = (clean_times, clean_prices)

            length = len(clean_prices) - 1 if len(clean_prices) >= 2 else 0
            if length > 0:
                series = pd.Series(clean_prices, index=pd.DatetimeIndex(clean_times, name='time'), name='mid_price')
            else:
                series = pd.Series([], dtype=np.float64)
            valid_series.append((series, length))
            if length > max_len:
                max_len = length

        starts = np.zeros((n, max_len), dtype=np.int64)
        ends = np.zeros((n, max_len), dtype=np.int64)
        returns = np.zeros((n, max_len), dtype=np.float64)
        lengths = np.zeros(n, dtype=np.int64)

        for i, (series, length) in enumerate(valid_series):
            if length > 0:
                asset = assets[i]
                anchor_asset = anchor_map.get(asset, asset)
                times_arr = series.index.values.astype(np.int64)
                prices_arr = series.values

                if anchor_asset != asset and anchor_asset in clean_series:
                    anchor_times, anchor_prices = clean_series[anchor_asset]
                    if len(anchor_times) > 0:
                        anchor_idx = np.searchsorted(anchor_times, times_arr, side="right") - 1
                        anchor_idx = np.clip(anchor_idx, 0, len(anchor_times) - 1)
                        anchor_at_t = anchor_prices[anchor_idx]
                        rets = (prices_arr[1:] - prices_arr[:-1]) / anchor_at_t[:-1] * RETURN_BPS_SCALE
                    else:
                        rets = np.zeros(length, dtype=np.float64)
                else:
                    rets = (prices_arr[1:] - prices_arr[:-1]) / prices_arr[:-1] * RETURN_BPS_SCALE

                starts[i, :length] = times_arr[:-1]
                ends[i, :length] = times_arr[1:]
                returns[i, :length] = rets
                lengths[i] = length

        return _compute_hy_matrix_numba(starts, ends, returns, lengths)

    @staticmethod
    def compute_covariance(times: np.ndarray, asset_names: np.ndarray, mid_prices: np.ndarray, assets: List[str], anchor_map: dict | None = None) -> np.ndarray:
        n = len(assets)
        if len(times) == 0 or n < 2:
            return np.zeros((n, n), dtype=np.float64)

        if anchor_map is None:
            anchor_map = {}

        # Pre-extract clean (time, price) for every asset so anchor lookups
        # can reuse them without re-scanning the full arrays.
        clean_series: dict = {}  # asset -> (clean_times, clean_prices)
        valid_series = []
        max_len = 0

        for col in assets:
            mask = asset_names == col
            prices = mid_prices[mask]
            times_masked = times[mask]

            is_spread = "-" in col
            if is_spread:
                valid_mask = ~np.isnan(prices)
            else:
                valid_mask = (prices > 0.0) & ~np.isnan(prices)

            clean_prices = prices[valid_mask]
            clean_times = times_masked[valid_mask]

            length = len(clean_prices) - 1 if len(clean_prices) >= 2 else 0
            clean_series[col] = (clean_times, clean_prices)
            valid_series.append((clean_times, clean_prices, length))

            if length > max_len:
                max_len = length

        starts = np.zeros((n, max_len), dtype=np.int64)
        ends = np.zeros((n, max_len), dtype=np.int64)
        returns = np.zeros((n, max_len), dtype=np.float64)
        lengths = np.zeros(n, dtype=np.int64)

        for i, (clean_times, clean_prices, length) in enumerate(valid_series):
            if length > 0:
                asset = assets[i]
                anchor_asset = anchor_map.get(asset, asset)

                if anchor_asset != asset and anchor_asset in clean_series:
                    # Spread: normalise by anchor price at t-1
                    anchor_times, anchor_prices = clean_series[anchor_asset]
                    if len(anchor_times) > 0:
                        # Index of most recent anchor price <= each spread time
                        anchor_idx = np.searchsorted(anchor_times, clean_times, side="right") - 1
                        anchor_idx = np.clip(anchor_idx, 0, len(anchor_times) - 1)
                        anchor_at_t = anchor_prices[anchor_idx]
                        # R_spr = (S_t - S_{t-1}) / P_anchor_{t-1} * BPS_SCALE
                        rets = (clean_prices[1:] - clean_prices[:-1]) / anchor_at_t[:-1] * RETURN_BPS_SCALE
                    else:
                        rets = np.zeros(length, dtype=np.float64)
                else:
                    # Outright: percentage return * BPS_SCALE
                    rets = (clean_prices[1:] - clean_prices[:-1]) / clean_prices[:-1] * RETURN_BPS_SCALE

                starts[i, :length] = clean_times[:-1]
                ends[i, :length] = clean_times[1:]
                returns[i, :length] = rets
                lengths[i] = length

        return _compute_hy_matrix_numba(starts, ends, returns, lengths)

    @classmethod
    def compute_correlation_pandas(cls, price_df: pd.DataFrame, assets: List[str], anchor_map: dict | None = None) -> np.ndarray:
        cov_mat = cls.compute_covariance_pandas(price_df, assets, anchor_map=anchor_map)
        cov_mat = cls.make_psd(cov_mat)
        return cls.covariance_to_correlation(cov_mat)

    @classmethod
    def compute_correlation(cls, times: np.ndarray, asset_names: np.ndarray, mid_prices: np.ndarray, assets: List[str], anchor_map: dict | None = None) -> np.ndarray:
        cov_mat = cls.compute_covariance(times, asset_names, mid_prices, assets, anchor_map=anchor_map)
        cov_mat = cls.make_psd(cov_mat)
        return cls.covariance_to_correlation(cov_mat)
    
    @staticmethod
    def covariance_to_correlation(cov_mat: np.ndarray) -> np.ndarray:
        diag = np.diag(cov_mat)
        
        if np.all(diag == 0):
            return np.eye(len(cov_mat), dtype=np.float64)

        with np.errstate(divide="ignore", invalid="ignore"):
            inv_std = 1.0 / np.sqrt(diag)

        inv_std[np.isinf(inv_std)] = 0
        inv_std[np.isnan(inv_std)] = 0

        D_inv = np.diag(inv_std)
        corr = D_inv @ cov_mat @ D_inv
        corr = np.clip(corr, -1.0, 1.0)
        np.fill_diagonal(corr, 1.0)
        return corr
    
    @staticmethod
    def _lw_analytic_alpha(cov: np.ndarray) -> float:
        """Covariance-only approximation of the Ledoit-Wolf shrinkage intensity
        toward μI (μ = tr Σ / N).

        Canonical LW (2004) needs the raw return matrix to estimate the variance
        of the sample-covariance entries; that assumption does not hold for the
        asynchronous Hayashi-Yoshida estimator, so we use the trace-moment
        approximation that depends on Σ alone. Returns α ∈ [0, 1].
        """
        n = cov.shape[0]
        mu = np.trace(cov) / n
        frob_sq = float(np.sum(cov ** 2))
        diff = cov - mu * np.eye(n)
        frob_diff_sq = float(np.sum(diff ** 2))
        if frob_diff_sq < 1e-30:
            return 0.0
        numerator = (frob_sq + (np.trace(cov) ** 2) / n) / (n + 2)
        return float(np.clip(numerator / frob_diff_sq, 0.0, 1.0))

    @staticmethod
    def _nearest_psd_projection(
        mat: np.ndarray,
        rel_epsilon: float = 1e-8,
        max_iter: int = 100,
        tol: float = 1e-8,
    ) -> np.ndarray:
        """Higham (2002) alternating-projections nearest-PSD matrix, preserving
        the input diagonal via Dykstra's correction.

        Iterate: (1) project onto the PSD cone by clipping eigenvalues at
        max_eig * rel_epsilon (tiny positive -> stays invertible); (2) project
        onto the fixed-diagonal set by resetting the diagonal to the input's.
        The Dykstra term ``dS`` keeps the iteration converging to the Frobenius
        projection onto the intersection. Linear convergence, O(N^3)/iter.

        The fixed diagonal is floored at a tiny positive value: a PSD matrix must
        have a nonnegative diagonal, so pinning it to a negative variance would
        make the {PSD} ∩ {fixed-diagonal} intersection empty and the result
        non-PSD. For valid covariances (diag >= 0) the floor is a no-op.
        """
        mat = (mat + mat.T) / 2.0
        diag = np.diag(mat)
        scale = max(float(np.abs(diag).max()), 1e-16)
        target_diag = np.maximum(diag, scale * rel_epsilon)
        Y = mat.copy()
        dS = np.zeros_like(mat)
        for _ in range(max_iter):
            R = Y - dS                              # Dykstra-corrected input
            w, V = np.linalg.eigh((R + R.T) / 2.0)
            max_eig = max(float(w.max()), 1e-16)
            w = np.maximum(w, max_eig * rel_epsilon)
            X = V @ np.diag(w) @ V.T                # PSD-cone projection
            dS = X - R                              # update correction
            Y_new = X.copy()
            np.fill_diagonal(Y_new, target_diag)    # fixed-diagonal projection
            denom = np.linalg.norm(Y, ord="fro")
            rel_change = np.linalg.norm(Y_new - Y, ord="fro") / max(denom, 1e-16)
            Y = Y_new
            if rel_change < tol:
                break
        return Y

    @staticmethod
    def make_psd(cov_mat: np.ndarray, rel_epsilon: float = 1e-8, method: str = "clip") -> np.ndarray:
        """Project a symmetric matrix onto the PSD cone.

        method="clip"       : floor eigenvalues at max_eig * rel_epsilon. This
                              pins the condition number κ at 1/rel_epsilon, which
                              leaves the downstream GMV inverse numerically
                              unstable (the optimiser loads onto the floored null
                              directions).
        method="clip_lw"    : clip, then apply analytic Ledoit-Wolf shrinkage
                              toward μI. Guarantees PSD *and* controls κ; α adapts
                              per matrix to how ill-conditioned the clipped result
                              is.
        method="nearest"    : Higham alternating-projections (Dykstra) nearest-PSD
                              matrix. Unlike clip, it restores the input diagonal
                              (variances) each iteration, returning the
                              Frobenius-nearest PSD matrix with the original
                              variances preserved.
        method="ls_nearest" : linear (Ledoit-Wolf) shrinkage toward μI first, then
                              the "nearest" projection on the shrunk matrix. The
                              diagonal is pinned to the *shrunk* variances.
        """
        cov_mat = (cov_mat + cov_mat.T) / 2.0
        eigenvalues, eigenvectors = np.linalg.eigh(cov_mat)
        max_eig = max(float(eigenvalues.max()), 1e-16)
        abs_epsilon = max_eig * rel_epsilon
        eigenvalues = np.maximum(eigenvalues, abs_epsilon)
        psd_cov = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T

        if method == "clip":
            return psd_cov
        if method == "clip_lw":
            n = psd_cov.shape[0]
            alpha = HayashiYoshidaEstimator._lw_analytic_alpha(psd_cov)
            mu = np.trace(psd_cov) / n
            return (1.0 - alpha) * psd_cov + alpha * mu * np.eye(n)
        if method == "nearest":
            return HayashiYoshidaEstimator._nearest_psd_projection(cov_mat, rel_epsilon)
        if method == "ls_nearest":
            n = cov_mat.shape[0]
            alpha = HayashiYoshidaEstimator._lw_analytic_alpha(cov_mat)
            mu = np.trace(cov_mat) / n
            shrunk = (1.0 - alpha) * cov_mat + alpha * mu * np.eye(n)
            return HayashiYoshidaEstimator._nearest_psd_projection(shrunk, rel_epsilon)
        raise ValueError(f"unknown make_psd method: {method!r}")
        

class DataProcessor:
    """[TRANSFORMER] Handles pandas logic: pivoting, resampling, and HY correlation math."""
    
    def __init__(self, bar_size: str = "1s", window_size: int = 100, stride: int = 10, fill_method: str = "ffill", target_horizon: int = 60, n_levels: int = 1):
        if target_horizon < 1:
            raise ValueError("target_horizon must be positive")
        self.bar_size = bar_size
        self.window_size = window_size
        self.stride = stride
        self.fill_method = fill_method
        self.target_horizon = target_horizon
        self.n_levels = n_levels

    def _raw_to_bars_and_ticks(self, df: pd.DataFrame, available_assets: list, min_total_size: float = 1.0, asset_map: dict = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """sample the data in the raw tick stream, produce a long table(price_df) and a raw tick table(tick_df)"""
        mask = df["symbol"].isin(SYMBOL_MAP)
        if not mask.any():
            return pd.DataFrame(), pd.DataFrame()

        valid_data = df[mask].copy()

        is_spread = valid_data["contract"].str.contains("-", regex=False)
        
        SPREAD_LOWER = -1e30
        SPREAD_UPPER = 1e30

        bid_ok = np.where(
            is_spread, 
            ~valid_data["bestBid"].isna() & (valid_data["bestBid"] >= SPREAD_LOWER) & (valid_data["bestBid"] <= SPREAD_UPPER), 
            (valid_data["bestBid"] > 0.0) & ~valid_data["bestBid"].isna()
        )
        
        offer_ok = np.where(
            is_spread, 
            ~valid_data["bestOffer"].isna() & (valid_data["bestOffer"] >= SPREAD_LOWER) & (valid_data["bestOffer"] <= SPREAD_UPPER), 
            (valid_data["bestOffer"] > 0.0) & ~valid_data["bestOffer"].isna()
        )

        valid_data = valid_data[
            bid_ok & offer_ok &
            (valid_data["bestBidSize"] + valid_data["bestOfferSize"] >= min_total_size)
        ].copy()

        if valid_data.empty: return pd.DataFrame(), pd.DataFrame()

        valid_data["asset_name"] = [SYMBOL_MAP[s] + "_" + str(c) for s, c in zip(valid_data["symbol"], valid_data["contract"])]

        assert(asset_map is not None)
        valid_data = valid_data[valid_data["asset_name"].isin(asset_map)].copy()
        if valid_data.empty: return pd.DataFrame(), pd.DataFrame()

        logical_map = {k: v[0] for k, v in asset_map.items()}
        sign_map = {k: v[1] for k, v in asset_map.items()}
        signs = valid_data["asset_name"].map(sign_map).astype(float).values
        valid_data["asset_name"] = valid_data["asset_name"].map(logical_map)

        bid = valid_data["bestBid"].values
        ask = valid_data["bestOffer"].values
        valid_data["mid_price"] = signs * (bid + ask) / 2

        # Canonicalise the L1 book under the spread sign flip. For sign=-1 the
        # instrument is negated (LME quotes `3M-MONTH`), so bid<->ask swap and
        # negate, and their sizes swap. mid stays signs*(bid+ask)/2 as above.
        pos = signs > 0
        bsz_raw = valid_data["bestBidSize"].astype(float).values
        asz_raw = valid_data["bestOfferSize"].astype(float).values
        c_bid = np.where(pos, bid, -ask)
        c_ask = np.where(pos, ask, -bid)
        c_bidsz = np.where(pos, bsz_raw, asz_raw)
        c_asksz = np.where(pos, asz_raw, bsz_raw)

        valid_data["bestBidSize"] = c_bidsz
        valid_data["bestOfferSize"] = c_asksz
        # Canonical bid-ask width (>= 0, invariant to the sign flip).
        valid_data["spread_width"] = np.maximum(c_ask - c_bid, 0.0)
        # Size-weighted micro price (canonical); fall back to mid when no size.
        denom_sz = c_bidsz + c_asksz
        micro = np.where(denom_sz > 0.0, (c_bidsz * c_ask + c_asksz * c_bid) / np.maximum(denom_sz, 1e-12), valid_data["mid_price"].values)
        valid_data["micro_price"] = micro

        features = ["mid_price", "bestBidSize", "bestOfferSize", "micro_price", "spread_width"]

        if self.n_levels > 1:
            for k in range(2, self.n_levels + 1):
                bid_col   = f"bidPrc_level_{k}"
                offer_col = f"offerPrc_level_{k}"
                bsz_col   = f"bidSize_level_{k}"
                osz_col   = f"offerSize_level_{k}"
                if bid_col not in valid_data.columns:
                    logger.error(f"Invalid column appear in the raw to bar translation:{bid_col},{offer_col},{bsz_col},{osz_col}")
                    raise Exception(f"Invalid column appear in the raw to bar translation:{bid_col},{offer_col},{bsz_col},{osz_col}")
                bidp = valid_data[bid_col].astype(float).values
                offp = valid_data[offer_col].astype(float).values
                bks  = valid_data[bsz_col].astype(float).values
                oks  = valid_data[osz_col].astype(float).values

                # Canonical level prices/sizes under the same sign flip.
                c_bidp = np.where(pos, bidp, -offp)
                c_offp = np.where(pos, offp, -bidp)
                c_bks  = np.where(pos, bks, oks)
                c_oks  = np.where(pos, oks, bks)

                valid_data[f"bidPrc_{k}"]    = c_bidp
                valid_data[f"offerPrc_{k}"]  = c_offp
                valid_data[f"bid_size_{k}"]  = np.log(np.maximum(c_bks, 0.0) + 1)
                valid_data[f"offer_size_{k}"] = np.log(np.maximum(c_oks, 0.0) + 1)
                features.extend([f"bidPrc_{k}", f"offerPrc_{k}",
                                  f"bid_size_{k}", f"offer_size_{k}"])
                                  
        mi = pd.MultiIndex.from_product([features, available_assets])
        
        tick_df = valid_data[["time", "asset_name", "mid_price"]].set_index("time")

        valid_data["bar_time"] = valid_data["time"].dt.floor(self.bar_size)
        last_ticks = valid_data.drop_duplicates(subset=["bar_time", "asset_name"], keep="last")
        
        price_df = last_ticks.pivot(index="bar_time", columns="asset_name", values=features)
        
        price_df = price_df.reindex(columns=mi)
        price_df.index.name = "time"
        
        return price_df, tick_df

    def clean_data(self, price_df: pd.DataFrame, asset_cols: List[str]) -> pd.DataFrame:
        """clean the nan value in the data and rigidly enforce fixed bar intervals"""
        
        if not price_df.empty:
            full_index = pd.date_range(
                start=price_df.index.min(), 
                end=price_df.index.max(), 
                freq=self.bar_size,
                name="time"
            )
            price_df = price_df.reindex(full_index)

        features = price_df.columns.get_level_values(0).unique()
        mi = pd.MultiIndex.from_product([features, asset_cols])
        data = price_df.reindex(columns=mi).copy() # put nan if asset_cols have no data
            
        for col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

        if "mid_price" in data.columns.levels[0]:
            # Outright price levels must stay strictly positive; a zero means
            # "no quote" and should be ffilled, not kept. Spreads are signed
            # and can legitimately be <= 0, so they are left untouched.
            price_feats = ["mid_price", "micro_price"]
            for k in range(2, self.n_levels + 1):
                price_feats += [f"bidPrc_{k}", f"offerPrc_{k}"]
            available_feats = set(data.columns.get_level_values(0))
            outright_cols = [c for c in data["mid_price"].columns if "-" not in c]
            for feat in price_feats:
                if feat not in available_feats:
                    continue
                for asset in outright_cols:
                    col = (feat, asset)
                    if col in data.columns:
                        data[col] = data[col].where(data[col] > 0.0, np.nan)

        return data.ffill() if self.fill_method == "ffill" else data.dropna()

    def compute_price_diffs(self, price_df: pd.DataFrame, anchor_map: dict | None = None) -> pd.DataFrame:
        """Build the dimensionless feature blocks consumed by ``process_data``.

        ch0 (anchor-aware return) and the L1 log-sizes are unchanged so that the
        HY baselines / historical-vol path that read ``x[..., 0]`` stay valid.
        The new microstructure features (OFI, relative spread, micro-price
        deviation, multi-level log-depth) are all dimensionless. Any log of a
        price uses the spread-safe operator ``Λ``: a plain ``ln(Q)`` for outright
        legs (Q > 0), and ``ln(1 + Q/P_3M)`` for signed calendar spreads, where
        ``P_3M`` is the contemporaneous 3M anchor price. The latter equals
        ``ln(P_3M + Q) - ln(P_3M)``, i.e. the log of the reconstructed outright
        price, which stays well-defined even when the raw spread mid is <= 0.
        """
        if anchor_map is None:
            anchor_map = {}

        features = price_df.columns.get_level_values(0).unique()
        parts = {}
        eps = 1e-9

        mid_df = price_df["mid_price"].copy() if "mid_price" in features else None

        # ch0: anchor-aware bps returns (UNCHANGED — baselines / historical vol
        # / VariancePredictor read this channel).
        if mid_df is not None:
            ret_df = pd.DataFrame(index=mid_df.index, columns=mid_df.columns, dtype=np.float64)
            for col in mid_df.columns:
                anchor_col = anchor_map.get(col, col)
                if anchor_col != col and anchor_col in mid_df.columns:
                    # Spread: R = (S_t - S_{t-1}) / P_anchor_{t-1} * BPS
                    denom = mid_df[anchor_col].shift(1)
                    ret_df[col] = (mid_df[col].diff() / denom) * RETURN_BPS_SCALE
                else:
                    # Outright: R = (P_t - P_{t-1}) / P_{t-1} * BPS
                    ret_df[col] = (mid_df[col].diff() / mid_df[col].shift(1)) * RETURN_BPS_SCALE
            parts["mid_price"] = ret_df.fillna(0)

        # ch1 / ch2: canonical L1 log-sizes (UNCHANGED).
        bb = price_df["bestBidSize"].fillna(0).clip(lower=0) if "bestBidSize" in features else None
        bo = price_df["bestOfferSize"].fillna(0).clip(lower=0) if "bestOfferSize" in features else None
        if bb is not None:
            parts["bestBidSize"] = np.log(bb + 1)
        if bo is not None:
            parts["bestOfferSize"] = np.log(bo + 1)

        # ch3: order-flow imbalance (dimensionless, in [-1, 1], no anchor).
        if bb is not None and bo is not None:
            parts["ofi"] = ((bb - bo) / (bb + bo + eps)).fillna(0)

        def lam(q: pd.Series, col: str, anchor_col: str) -> pd.Series:
            """Spread-safe log of a price-level quantity q for asset `col`."""
            if "-" in col and anchor_col in mid_df.columns:
                ratio = 1.0 + q / mid_df[anchor_col]
                return np.log(ratio.clip(lower=eps))
            return np.log(q.clip(lower=eps))

        has_width = "spread_width" in features
        has_micro = "micro_price" in features
        l1_bid = l1_ask = None
        if mid_df is not None and has_width:
            half = price_df["spread_width"] / 2.0
            l1_bid = mid_df - half
            l1_ask = mid_df + half

        # ch4: relative bid-ask spread. Denominator is the own mid for outright
        # legs and the (always positive) 3M anchor for signed spreads.
        if mid_df is not None and has_width:
            width_df = price_df["spread_width"]
            rs = pd.DataFrame(index=mid_df.index, columns=mid_df.columns, dtype=np.float64)
            for col in mid_df.columns:
                anchor_col = anchor_map.get(col, col)
                if "-" in col and anchor_col in mid_df.columns:
                    denom = mid_df[anchor_col]
                else:
                    denom = mid_df[col]
                rs[col] = width_df[col] / denom.replace(0.0, np.nan)
            parts["rel_spread"] = rs.fillna(0)

        # ch5: micro-price deviation  Λ(micro) - Λ(mid).
        if mid_df is not None and has_micro:
            micro_df = price_df["micro_price"]
            md = pd.DataFrame(index=mid_df.index, columns=mid_df.columns, dtype=np.float64)
            for col in mid_df.columns:
                anchor_col = anchor_map.get(col, col)
                md[col] = lam(micro_df[col], col, anchor_col) - lam(mid_df[col], col, anchor_col)
            parts["micro_dev"] = md.fillna(0)

        # Per-level log-depth (replaces the old 1e11-scaled absolute diff) plus
        # the passthrough canonical log-sizes.
        for k in range(2, self.n_levels + 1):
            bidprc, offprc = f"bidPrc_{k}", f"offerPrc_{k}"
            bsz, osz = f"bid_size_{k}", f"offer_size_{k}"
            if bidprc in features and l1_bid is not None:
                bidp_df = price_df[bidprc]
                offp_df = price_df[offprc]
                lbd = pd.DataFrame(index=mid_df.index, columns=mid_df.columns, dtype=np.float64)
                lod = pd.DataFrame(index=mid_df.index, columns=mid_df.columns, dtype=np.float64)
                for col in mid_df.columns:
                    anchor_col = anchor_map.get(col, col)
                    lbd[col] = lam(l1_bid[col], col, anchor_col) - lam(bidp_df[col], col, anchor_col)
                    lod[col] = lam(offp_df[col], col, anchor_col) - lam(l1_ask[col], col, anchor_col)
                parts[f"log_bid_depth_{k}"] = lbd.fillna(0)
                parts[f"log_offer_depth_{k}"] = lod.fillna(0)
            if bsz in features:
                parts[bsz] = price_df[bsz].fillna(0)
            if osz in features:
                parts[osz] = price_df[osz].fillna(0)

        return pd.concat(parts, axis=1)

    def process_data(self, filled_prices: pd.DataFrame, raw_tick_df: pd.DataFrame, mixed_assets: List[str], outright_assets: List[str], M: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[pd.Timestamp]]:
        """Compute X features, reconstructed outright HY correlation Y, and outright prices.

        Inputs are indexed over `mixed_assets` (the HY-observable universe of
        3M outrights + MAR-3M/DEC-3M spreads).  The HY covariance is computed
        in mixed space and lifted to outright space via the linear map M so
        that downstream targets and prices are expressed over `outright_assets`.
        Per-metal positional alignment guarantees node i in the mixed feature
        tensor corresponds to outright row i in the target correlation.
        """
        anchor_map = build_anchor_map(mixed_assets)
        clean_returns = self.compute_price_diffs(filled_prices, anchor_map=anchor_map)

        X_data, Y_data, V_data, P_start_data, P_end_data, timestamps = [], [], [], [], [], []
        total_sampled = len(filled_prices)

        def get_arr(feat):
            if feat in clean_returns.columns.get_level_values(0).unique():
                return clean_returns[feat][mixed_assets].values
            return np.zeros((total_sampled, len(mixed_assets)), dtype=np.float32)

        arr_mid = get_arr("mid_price")
        arr_bid = get_arr("bestBidSize")
        arr_off = get_arr("bestOfferSize")
        arr_ofi = get_arr("ofi")
        arr_spr = get_arr("rel_spread")
        arr_micro = get_arr("micro_dev")
        level_arrs = []
        for k in range(2, self.n_levels + 1):
            level_arrs.append((
                get_arr(f"log_bid_depth_{k}"),
                get_arr(f"log_offer_depth_{k}"),
                get_arr(f"bid_size_{k}"),
                get_arr(f"offer_size_{k}"),
            ))

        tick_times = raw_tick_df.index.to_numpy(dtype="datetime64[ns]").astype(np.int64)
        tick_assets = raw_tick_df["asset_name"].values
        tick_prices = raw_tick_df["mid_price"].values

        # Bars are labelled by their opening time and store the last quote.
        closes = filled_prices.index + pd.Timedelta(self.bar_size)
        close_ns = closes.to_numpy(dtype="datetime64[ns]").astype(np.int64)

        mid_mixed_arr = filled_prices["mid_price"][mixed_assets].values
        mid_outright_arr = reconstruct_outright_prices(mid_mixed_arr, mixed_assets, outright_assets)

        for t in range(self.window_size, total_sampled, self.stride):
            if t + self.target_horizon - 1 >= total_sampled:
                break

            start_x = t - self.window_size
            n_feat = 6 + 4 * len(level_arrs)
            x_window = np.zeros((self.window_size, len(mixed_assets), n_feat), dtype=np.float32)
            x_window[:, :, 0] = arr_mid[start_x:t] / CH0_INPUT_SCALE
            x_window[:, :, 1] = arr_bid[start_x:t] / FEATURE_SIZE_SCALE
            x_window[:, :, 2] = arr_off[start_x:t] / FEATURE_SIZE_SCALE
            x_window[:, :, 3] = arr_ofi[start_x:t]                       # already in [-1, 1]
            x_window[:, :, 4] = arr_spr[start_x:t] / FEATURE_SPREAD_SCALE
            x_window[:, :, 5] = arr_micro[start_x:t] / FEATURE_MICRO_SCALE
            for j, (arr_bd, arr_od, arr_bs, arr_os) in enumerate(level_arrs):
                base = 6 + 4 * j
                x_window[:, :, base + 0] = arr_bd[start_x:t] / FEATURE_DEPTH_SCALE
                x_window[:, :, base + 1] = arr_od[start_x:t] / FEATURE_DEPTH_SCALE
                x_window[:, :, base + 2] = arr_bs[start_x:t] / FEATURE_SIZE_SCALE
                x_window[:, :, base + 3] = arr_os[start_x:t] / FEATURE_SIZE_SCALE

            # Hold from the last input close through exactly H future bars.
            first, last = t - 1, t + self.target_horizon - 1
            start_idx, end_idx = np.searchsorted(tick_times, close_ns[[first, last]])

            if start_idx >= end_idx:
                continue

            # Include the move from the entry quote to the first trade.
            # A tick exactly on the boundary belongs to the new bar.
            entry = np.full(len(mixed_assets), close_ns[first] - 1, dtype=np.int64)
            window_times = np.concatenate((entry, tick_times[start_idx:end_idx]))
            window_assets = np.concatenate((mixed_assets, tick_assets[start_idx:end_idx]))
            window_prices = np.concatenate((mid_mixed_arr[first], tick_prices[start_idx:end_idx]))

            cov_mix = HayashiYoshidaEstimator.compute_covariance(
                window_times, window_assets, window_prices,
                assets=mixed_assets, anchor_map=anchor_map,
            )

            # Lift mixed-space covariance to outright space, then normalise.
            cov_out = M @ cov_mix @ M.T
            cov_out = cov_out / self.target_horizon

            # Compute target_vol AFTER make_psd so that V and Y are taken from
            # the *same* matrix. Otherwise D_ret @ Y @ D_ret (used downstream
            # to reconstruct the covariance) is a re-scaled, non-PSD-preserving
            # version of cov_out, which breaks GMV optimisation.
            # Clip negative eigenvalues without imposing a shrinkage prior.
            cov_out = HayashiYoshidaEstimator.make_psd(cov_out, method="clip")
            target_vol = np.sqrt(np.maximum(np.diag(cov_out), 1e-12))
            hy_corr = HayashiYoshidaEstimator.covariance_to_correlation(cov_out)

            X_data.append(x_window)
            Y_data.append(hy_corr)
            V_data.append(target_vol)
            P_start_data.append(mid_outright_arr[first])
            P_end_data.append(mid_outright_arr[last])
            timestamps.append(closes[last])

        return (np.array(X_data, dtype=np.float32), np.array(Y_data, dtype=np.float32),
                np.array(V_data, dtype=np.float32), np.array(P_start_data, dtype=np.float32),
                np.array(P_end_data, dtype=np.float32), timestamps)

    def iter_process(self, raw_stream: Iterator[pd.DataFrame], mixed_assets: list, outright_assets: list, get_asset_map=None):
        """Stream chunks of (X, Y, V, P_start, P_end, T) windows.

        `mixed_assets` is the HY-observable universe consumed for ticks and
        features; `outright_assets` is the model-target universe whose
        correlation matrix is reconstructed from the mixed-space HY output.
        """
        M = build_reconstruction_matrix(mixed_assets, outright_assets)
        price_buffer = []
        tick_buffer = []
        accumulated_price_len = 0

        for raw_chunk in raw_stream:
            ref_time = pd.Timestamp(raw_chunk["time"].iloc[0])
            asset_map = get_asset_map(ref_time) #mapping from logical asset map to real asset according to the time(change for all the chunk, so the chunk can't be longer than 1 day)
            price_df, tick_df = self._raw_to_bars_and_ticks(raw_chunk, mixed_assets, asset_map=asset_map) 

            if price_df.empty:
                continue

            price_buffer.append(price_df)
            tick_buffer.append(tick_df)
            accumulated_price_len += len(price_df)

            required_len = self.window_size + self.target_horizon

            if accumulated_price_len >= required_len:
                combined_price = pd.concat(price_buffer)
                combined_price = combined_price[~combined_price.index.duplicated(keep="last")].sort_index()
                combined_tick = pd.concat(tick_buffer)
                filled_prices = self.clean_data(combined_price, mixed_assets)

                X_chunk, Y_chunk, V_chunk, P_start_chunk, P_end_chunk, T_chunk = self.process_data(filled_prices, combined_tick, mixed_assets, outright_assets, M)
                if len(T_chunk) > 0:
                    yield X_chunk, Y_chunk, V_chunk, P_start_chunk, P_end_chunk, T_chunk
                
                L = len(filled_prices)

                last_t = None
                for t in range(self.window_size, L, self.stride):
                    if t + self.target_horizon - 1 >= L:
                        break
                    last_t = t

                if last_t is None:
                    price_buffer = [filled_prices]
                    tick_buffer = [combined_tick]
                    accumulated_price_len = len(filled_prices)
                    continue

                t_next_start = last_t + self.stride
                keep_start_idx = max(0, t_next_start - self.window_size)

                remainder_price = filled_prices.iloc[keep_start_idx:].copy()
                if remainder_price.empty:
                    price_buffer = []
                    tick_buffer = []
                    accumulated_price_len = 0
                    continue

                cutoff_time = remainder_price.index[0]
                remainder_tick = combined_tick[combined_tick.index >= cutoff_time].copy()
                price_buffer = [remainder_price]
                tick_buffer = [remainder_tick]
                accumulated_price_len = len(remainder_price)

        if price_buffer and accumulated_price_len > 0:
            logger.warning(
                "iter_process: %d bar rows remain in the buffer at end of stream "
                "(need %d = window_size + target_horizon). These samples are discarded.",
                accumulated_price_len,
                self.window_size + self.target_horizon,
            )

class CorrelationMatrix:
    @staticmethod
    def compute_rolling(
        prices: pd.DataFrame, window: int, asset_col: str, other_cols: List[str]
    ) -> pd.DataFrame:
        returns = np.log(prices / prices.shift(1)).fillna(0)

        ref_returns = returns[asset_col]
        rolling_corrs = pd.DataFrame(index=returns.index)

        for col in other_cols:
            rolling_corrs[col] = ref_returns.rolling(window).corr(returns[col])

        return rolling_corrs

    @staticmethod
    def get_off_diagonal_mask(n: int, device: str = "cpu") -> np.ndarray:
        mask = np.tril(np.ones((n, n)), k=-1).astype(bool)
        return mask