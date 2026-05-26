"""Curated LME asset universe with spread-based covariance reconstruction.

Two parallel asset lists are exposed:

  OUTRIGHT_ASSETS  — model-facing target: {Cash, 3M, MAR, DEC} per metal (20 items).
  MIXED_ASSETS     — HY-input proxy:      {Cash, 3M, MAR-3M, DEC-3M} per metal (20 items).

MAR and DEC single-leg outrights are essentially silent on LME Select, so the
HY estimator runs on the MIXED universe (3M outright + MAR-3M / DEC-3M calendar
spreads, both of which carry dense electronic-book ticks) and the outright
covariance is recovered algebraically from the identity

    P_MAR = P_3M + S_{MAR-3M}    =>    R_MAR = R_3M + R_{MAR-3M}

via a sparse linear map M (see ``data.reconstruction``).

The two lists share identical length and per-metal ordering — position i in
MIXED corresponds to position i in OUTRIGHT — so the graph-transformer model
can keep N_in == N_out without any architecture change.

LME spread quote direction (front-leg-first)
--------------------------------------------
LME always names calendar spreads with the EARLIER-delivering leg first.  The
3M tenor is a rolling 3-months-forward contract, so a dated contract delivering
before 3M is quoted as `MONTH{yy}-3M`, while one delivering after 3M is quoted
as `3M-MONTH{yy}`.  This rotates with the calendar:

    - In Jan, active MAR25 delivers in ~2 months  → `MAR25-3M`
    - In Feb-Dec, active MAR26 delivers in 10+ months → `3M-MAR26`
    - In Sep-Oct, active DEC25 delivers within 3 months → `DEC25-3M`
    - In May-Aug, active DEC25 delivers 4-7 months out → `3M-DEC25`

`resolve_asset_map` picks the format that matches the data at `ref` and
records a sign multiplier (+1 for `MONTH-3M`, -1 for `3M-MONTH`) so that the
processor can normalise the spread series into a single canonical convention
(`MONTH - 3M`) before any downstream covariance arithmetic.
"""

import pandas as pd
from typing import Optional, Tuple

# (symbol_code, human_name, contract_prefix)
_METALS = [
    ("AH", "Aluminum (Al)", "AHD"),
    ("CA", "Copper (Cu)",   "CAD"),
    ("PB", "Lead (Pb)",     "PBD"),
    ("NI", "Nickel (Ni)",   "NID"),
    ("ZS", "Zinc (Zn)",     "ZSD"),
]

_CONSTANT_SUFFIXES = ["C", "3M"]

# Rollover thresholds: (month, day) on/after which we step to year+1
_MAR_ROLL = (2, 1)   # Feb 1 → switch to next year's March contract
_DEC_ROLL = (11, 1)  # Nov 1 → switch to next year's December contract


def _active_mar_year(ref: pd.Timestamp) -> int:
    if (ref.month, ref.day) < _MAR_ROLL:
        return ref.year
    return ref.year + 1


def _active_dec_year(ref: pd.Timestamp) -> int:
    if (ref.month, ref.day) < _DEC_ROLL:
        return ref.year
    return ref.year + 1


def _build_outright_assets() -> list:
    """Per metal: Cash, 3M, MAR, DEC. These are the model's prediction targets."""
    assets = []
    for _, name, prefix in _METALS:
        for suf in _CONSTANT_SUFFIXES:
            assets.append(f"{name}_{prefix}{suf}")
        assets.append(f"{name}_{prefix}MAR")
        assets.append(f"{name}_{prefix}DEC")
    return sorted(assets)


def _build_mixed_assets() -> list:
    """Per metal: Cash, 3M, MAR-3M spread, DEC-3M spread. These feed the HY estimator."""
    assets = []
    for _, name, prefix in _METALS:
        for suf in _CONSTANT_SUFFIXES:
            assets.append(f"{name}_{prefix}{suf}")
        assets.append(f"{name}_{prefix}MAR-3M")
        assets.append(f"{name}_{prefix}DEC-3M")
    return sorted(assets)


OUTRIGHT_ASSETS: list = _build_outright_assets()
MIXED_ASSETS: list = _build_mixed_assets()

# Backwards-compatible alias used by older callers / scripts.
LOGICAL_ASSETS: list = OUTRIGHT_ASSETS

# Map metal name -> contract prefix, e.g. "Aluminum (Al)" -> "AHD"
METAL_TO_PREFIX: dict = {name: prefix for _, name, prefix in _METALS}


# A dated leg is treated as "front of 3M" (and quoted MONTH-3M) when it
# delivers within this many days of `ref`.  Outside this band the data uses
# `3M-MONTH` instead.  Roughly 3 months + 10-day buffer to absorb the LME
# 3rd-Wednesday delivery jitter around the boundary.
_FRONT_OF_3M_DAYS = 100


def _delivery_date(year: int, month: int) -> pd.Timestamp:
    """Approximate LME monthly delivery (3rd Wednesday); day=15 is close enough."""
    return pd.Timestamp(year=year, month=month, day=15)


def _spread_form(ref: pd.Timestamp, year: int, month_letters: str) -> Tuple[str, int]:
    """Return (actual_contract_suffix, sign_multiplier) for a dated-vs-3M spread.

    sign_multiplier = +1 when LME quotes the spread as `MONTH{yy}-3M`
                         (the dated leg is before 3M, our canonical direction).
    sign_multiplier = -1 when LME quotes it as `3M-MONTH{yy}`
                         (we negate the mid-price at ingest so the logical
                          series always represents `MONTH - 3M`).
    """
    month_num = {"MAR": 3, "DEC": 12}[month_letters]
    days_to_delivery = (_delivery_date(year, month_num) - ref).days
    yy = f"{year % 100:02d}"
    if 0 < days_to_delivery < _FRONT_OF_3M_DAYS:
        return f"{month_letters}{yy}-3M", +1
    return f"3M-{month_letters}{yy}", -1


def resolve_asset_map(ref: pd.Timestamp) -> dict:
    """Return {actual_contract_asset_name: (logical_asset_name, sign)} for `ref`.

    The HY pipeline ingests only MIXED contracts; this map covers:
      - Cash and 3M outrights (sign=+1, actual == logical)
      - The active MAR-vs-3M calendar spread, in whichever direction LME
        is currently quoting it (sign records the flip needed to land on
        our canonical `MAR - 3M` convention).
      - The active DEC-vs-3M calendar spread, same treatment.
    """
    mar_year = _active_mar_year(ref)
    dec_year = _active_dec_year(ref)
    mar_suffix, mar_sign = _spread_form(ref, mar_year, "MAR")
    dec_suffix, dec_sign = _spread_form(ref, dec_year, "DEC")

    mapping: dict = {}
    for _, name, prefix in _METALS:
        for suf in _CONSTANT_SUFFIXES:
            logical = f"{name}_{prefix}{suf}"
            mapping[logical] = (logical, +1)

        mar_logical = f"{name}_{prefix}MAR-3M"
        mapping[f"{name}_{prefix}{mar_suffix}"] = (mar_logical, mar_sign)

        dec_logical = f"{name}_{prefix}DEC-3M"
        mapping[f"{name}_{prefix}{dec_suffix}"] = (dec_logical, dec_sign)

    return mapping
