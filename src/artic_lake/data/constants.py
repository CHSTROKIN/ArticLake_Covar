"""Shared constants for the data pipeline."""

from typing import Dict

# Mapping from Arrow symbol labels to the generic metal names.
SYMBOL_MAP = {
    "AH": "Aluminum (Al)",
    "CA": "Copper (Cu)",
    "NI": "Nickel (Ni)",
    "PB": "Lead (Pb)",
    "ZS": "Zinc (Zn)",
}

# Earliest timestamp considered valid when filtering raw Arrow data. Rows
# with timestamps before this date are treated as corrupted/sentinel values.
MIN_VALID_TIME = "2020-01-01"

# Feature normalisation constants.
# With bps-scaled percentage returns, values are O(0.01-100), so no
# massive rescaling is needed (1.0 = no-op).
FEATURE_RETURN_SCALE: float = 1.0
FEATURE_SIZE_SCALE: float = 10.0

# Basis-point scaling factor: percentage returns are multiplied by this
# to avoid numerical underflow in neural networks and HY estimation.
#   R_bps = (P_t - P_{t-1}) / P_{t-1} * 10000
# Correlation matrix is invariant to constant scaling; covariance is
# recovered as  Sigma_true = Sigma_pred / RETURN_BPS_SCALE^2.
RETURN_BPS_SCALE: float = 10000.0

# Metal name -> contract prefix (derived from curated_assets._METALS).
METAL_TO_PREFIX: Dict[str, str] = {
    "Aluminum (Al)": "AHD",
    "Copper (Cu)":   "CAD",
    "Lead (Pb)":     "PBD",
    "Nickel (Ni)":   "NID",
    "Zinc (Zn)":     "ZSD",
}


def build_anchor_map(available_assets: list) -> Dict[str, str]:
    """Return {asset: anchor_asset} using a universal per-metal 3M anchor.

    Every asset of metal M (outright or spread) normalises its returns by the
    same metal's 3M price.  3M itself anchors on itself (i.e. self-return).
    This uniform denominator is what makes the spread-to-outright covariance
    reconstruction algebraically exact:

        R_MAR_outright = R_3M + R_{MAR-3M}     (all in the same 3M-anchored units)

    Falls back to self-anchoring when the metal's 3M is not in the asset set
    (defensive — should not occur with the curated universe).
    """
    asset_set = set(available_assets)
    anchor_map: Dict[str, str] = {}

    for asset in available_assets:
        metal_name, _, _ = asset.rpartition("_")
        prefix = METAL_TO_PREFIX.get(metal_name)
        if prefix is None:
            anchor_map[asset] = asset
            continue
        anchor = f"{metal_name}_{prefix}3M"
        anchor_map[asset] = anchor if anchor in asset_set else asset

    return anchor_map
