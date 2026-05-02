"""Shared constants for the data pipeline."""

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

# Feature normalisation constants (derived from Oct 2025 LME tick data).
# Feature 0 (log returns):  raw std ≈ 1e-4  →  ×10_000 brings std to ≈ 1.0
# Features 1-2 (log sizes): raw std ≈ 10.9  →  ÷10    brings std to ≈ 1.1
FEATURE_RETURN_SCALE: float = 10_000.0
FEATURE_SIZE_SCALE: float = 10.0
