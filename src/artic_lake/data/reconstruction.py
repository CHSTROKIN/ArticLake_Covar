"""Spread-to-outright covariance reconstruction.

LME single-leg MAR / DEC contracts have essentially zero tick liquidity on the
electronic book — curve trading flows through the dense 3M outright plus
calendar spreads (e.g. AHDMAR25-3M).  We therefore run the Hayashi-Yoshida
estimator on a "mixed" universe of  {Cash, 3M, MAR-3M, DEC-3M}  per metal and
recover the desired outright covariance via the identity

    P_MAR = P_3M + S_{MAR-3M}    =>    R_MAR = R_3M + R_{MAR-3M}

which is exact when all returns share the same denominator (universal 3M
anchor).  In matrix form, with rows = outright legs and cols = mixed legs:

         C  3M  MAR-3M  DEC-3M
    C  [ 1   0    0       0 ]
    3M [ 0   1    0       0 ]
    MAR[ 0   1    1       0 ]
    DEC[ 0   1    0       1 ]

The block is repeated per metal (block-diagonal across metals), giving a
sparse (n_out, n_mix) map M with  Sigma_out = M @ Sigma_mix @ M.T.
"""

import numpy as np
from typing import List

from artic_lake.data.constants import METAL_TO_PREFIX


def build_reconstruction_matrix(mixed_assets: List[str], outright_assets: List[str]) -> np.ndarray:
    """Build the (n_out, n_mix) linear map M with  Sigma_out = M @ Sigma_mix @ M.T.

    Both lists must share the same per-metal structure:
      mixed:    {Cash, 3M, MAR-3M, DEC-3M}
      outright: {Cash, 3M, MAR,    DEC   }
    """
    M = np.zeros((len(outright_assets), len(mixed_assets)), dtype=np.float64)
    mix_idx = {a: i for i, a in enumerate(mixed_assets)}
    out_idx = {a: i for i, a in enumerate(outright_assets)}

    for metal_name, prefix in METAL_TO_PREFIX.items():
        i_C  = mix_idx[f"{metal_name}_{prefix}C"]
        i_3M = mix_idx[f"{metal_name}_{prefix}3M"]
        i_MS = mix_idx[f"{metal_name}_{prefix}MAR-3M"]
        i_DS = mix_idx[f"{metal_name}_{prefix}DEC-3M"]

        j_C  = out_idx[f"{metal_name}_{prefix}C"]
        j_3M = out_idx[f"{metal_name}_{prefix}3M"]
        j_M  = out_idx[f"{metal_name}_{prefix}MAR"]
        j_D  = out_idx[f"{metal_name}_{prefix}DEC"]

        M[j_C,  i_C]  = 1.0
        M[j_3M, i_3M] = 1.0
        M[j_M,  i_3M] = 1.0;  M[j_M, i_MS] = 1.0
        M[j_D,  i_3M] = 1.0;  M[j_D, i_DS] = 1.0

    return M


def reconstruct_outright_prices(mid_mixed: np.ndarray, mixed_assets: List[str], outright_assets: List[str]) -> np.ndarray:
    """Map a (T, n_mix) array of mid prices to (T, n_out) outright prices.

    Outright Cash / 3M are copied; MAR / DEC are reconstructed as P_3M + S.
    """
    if mid_mixed.ndim != 2:
        raise ValueError(f"mid_mixed must be 2D, got shape {mid_mixed.shape}")

    T = mid_mixed.shape[0]
    n_out = len(outright_assets)
    out = np.zeros((T, n_out), dtype=mid_mixed.dtype)
    mix_idx = {a: i for i, a in enumerate(mixed_assets)}
    out_idx = {a: i for i, a in enumerate(outright_assets)}

    for metal_name, prefix in METAL_TO_PREFIX.items():
        i_C  = mix_idx[f"{metal_name}_{prefix}C"]
        i_3M = mix_idx[f"{metal_name}_{prefix}3M"]
        i_MS = mix_idx[f"{metal_name}_{prefix}MAR-3M"]
        i_DS = mix_idx[f"{metal_name}_{prefix}DEC-3M"]

        j_C  = out_idx[f"{metal_name}_{prefix}C"]
        j_3M = out_idx[f"{metal_name}_{prefix}3M"]
        j_M  = out_idx[f"{metal_name}_{prefix}MAR"]
        j_D  = out_idx[f"{metal_name}_{prefix}DEC"]

        out[:, j_C]  = mid_mixed[:, i_C]
        out[:, j_3M] = mid_mixed[:, i_3M]
        out[:, j_M]  = mid_mixed[:, i_3M] + mid_mixed[:, i_MS]
        out[:, j_D]  = mid_mixed[:, i_3M] + mid_mixed[:, i_DS]

    return out
