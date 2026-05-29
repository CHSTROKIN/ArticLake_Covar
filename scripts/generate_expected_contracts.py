"""Generate expected contract names searched for each day, 2025-01-01 to 2025-12-31.

For constant tenors (Cash "C", 3M "3M") the contract name never changes.
For calendar spread tenors (MAR-3M, DEC-3M) the contract name rotates with
the LME quoting convention — this script makes those rotations explicit.

Output CSV columns:
  date          - calendar date (YYYY-MM-DD)
  metal_code    - LME symbol code, e.g. "CA"
  metal_name    - human name, e.g. "Copper (Cu)"
  contract      - raw contract identifier as it appears in Arrow data, e.g. "CAD3M"
  logical_asset - canonical model-side name, e.g. "Copper (Cu)_CADMAR-3M"
  sign          - +1 if direction is canonical, -1 if negated at ingest
  is_spread     - True for MAR/DEC calendar spreads, False for outrights

A pivot table (one row per date, one column per logical asset) is also saved
as a separate file so the daily rotation of spread contracts is easy to scan.
"""

import sys
import os
import importlib.util

# Import curated_assets directly (bypasses the package __init__ which pulls numba)
_repo_root = os.path.join(os.path.dirname(__file__), "..")
_data_dir = os.path.join(_repo_root, "src", "artic_lake", "data")

def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_curated = _load("curated_assets", os.path.join(_data_dir, "curated_assets.py"))
_constants = _load("constants", os.path.join(_data_dir, "constants.py"))

resolve_asset_map = _curated.resolve_asset_map
_METALS = _curated._METALS
SYMBOL_MAP = _constants.SYMBOL_MAP

import pandas as pd

# Reverse map: metal_name -> symbol_code
NAME_TO_CODE = {v: k for k, v in SYMBOL_MAP.items()}


def generate_rows(start: str = "2025-01-01", end: str = "2025-12-31") -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="D")
    rows = []

    for date in dates:
        asset_map = resolve_asset_map(date)
        for actual_asset, (logical_asset, sign) in asset_map.items():
            # actual_asset is e.g. "Copper (Cu)_CADMAR25-3M"
            # contract is everything after the first "_"
            metal_name, _, contract = actual_asset.partition("_")
            metal_code = NAME_TO_CODE.get(metal_name, "")
            is_spread = "-" in contract
            rows.append({
                "date":          date.strftime("%Y-%m-%d"),
                "metal_code":    metal_code,
                "metal_name":    metal_name,
                "contract":      contract,
                "logical_asset": logical_asset,
                "sign":          sign,
                "is_spread":     is_spread,
            })

    df = pd.DataFrame(rows)
    df = df.sort_values(["date", "metal_code", "is_spread", "contract"]).reset_index(drop=True)
    return df


def generate_pivot(df: pd.DataFrame) -> pd.DataFrame:
    """Wide table: rows = dates, columns = all logical asset short names, values = actual contract.

    Column name format: "{metal_abbr}_{tenor}", e.g. "Cu_3M", "Cu_C", "Cu_MAR-3M", "Cu_DEC-3M".
    Cash and 3M columns are constant across all days; spread columns rotate with the calendar.
    """
    def short(logical: str) -> str:
        # logical is e.g. "Copper (Cu)_CADMAR-3M"
        metal_name, _, rest = logical.partition("_")
        metal_abbr = metal_name.split("(")[1].rstrip(")")   # e.g. "Cu"
        tenor = rest[3:]                                     # drop 3-char prefix, e.g. "MAR-3M"
        return f"{metal_abbr}_{tenor}"

    data = df.copy()
    data["col"] = data["logical_asset"].apply(short)

    pivot = data.pivot(index="date", columns="col", values="contract")
    pivot = pivot.sort_index().reset_index()
    pivot.columns.name = None

    # Sort columns: metal alphabetically, then tenor in order C, 3M, MAR-3M, DEC-3M
    tenor_order = {"C": 0, "3M": 1, "MAR-3M": 2, "DEC-3M": 3}
    non_date = [c for c in pivot.columns if c != "date"]
    non_date.sort(key=lambda c: (c.split("_")[0], tenor_order.get(c.split("_", 1)[1], 99)))
    pivot = pivot[["date"] + non_date]
    return pivot


def main():
    out_dir = os.path.dirname(__file__)

    print("Generating expected contracts 2025-01-01 → 2025-12-31 …")
    df = generate_rows()

    long_path = os.path.join(out_dir, "expected_contracts_2025.csv")
    df.to_csv(long_path, index=False)
    print(f"  Long format : {long_path}  ({len(df)} rows)")

    pivot = generate_pivot(df)
    pivot_path = os.path.join(out_dir, "expected_spreads_pivot_2025.csv")
    pivot.to_csv(pivot_path, index=False)
    print(f"  Spread pivot: {pivot_path}  ({len(pivot)} rows × {len(pivot.columns)} cols)")

    # Print a small sample to verify
    print("\nSample rows (first day):")
    print(df[df["date"] == "2025-01-01"].to_string(index=False))
    print("\nSpread pivot (first 5 rows):")
    print(pivot.head(5).to_string(index=False))

    # Show dates where any contract name changes (spreads rotate; outrights are constant)
    all_asset_cols = [c for c in pivot.columns if c != "date"]
    changes = pivot[all_asset_cols].ne(pivot[all_asset_cols].shift()).any(axis=1)
    change_dates = pivot.loc[changes, "date"].tolist()
    spread_cols = [c for c in all_asset_cols if c.endswith("-3M")]
    print(f"\nContract rollover dates ({len(change_dates)}) — spread columns only shown for brevity:")
    for d in change_dates:
        print(f"  {d}")
        print(pivot.loc[pivot["date"] == d, ["date"] + spread_cols].to_string(index=False))


if __name__ == "__main__":
    main()
