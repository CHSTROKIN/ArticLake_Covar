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
