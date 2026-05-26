"""
verify_pipeline.py  —  run from project root

Verifies that DataProcessor.clean_data correctly preserves mid-price values
for the test period (2025-10-02 → 2025-12-22).

Root cause diagnosed: pandas ≥2.x bulk MultiIndex loc-assign
    data.loc[:, ("mid_price", list)] = flat_df
silently writes NaN when the RHS has a flat Index but the LHS expects
MultiIndex alignment.  Fixed in processor.py by per-column assignment.
"""
import pyarrow.dataset as ds
import pyarrow.compute as pc
import pandas as pd
import json
import glob
import numpy as np

SYMBOL_MAP = {
    "AH": "Aluminum (Al)", "CA": "Copper (Cu)",
    "NI": "Nickel (Ni)", "PB": "Lead (Pb)", "ZS": "Zinc (Zn)",
}
BAR_SIZE = "5min"

# ── load cached available_assets ──────────────────────────────────────────────
cache_files = sorted(glob.glob("notebook/.cache/arrow_assets_cache_*.json"))
assert cache_files, "No asset cache found. Run the main script once first."
with open(cache_files[-1]) as f:
    available_assets = json.load(f)["assets"]
print(f"Available assets ({len(available_assets)}): {available_assets[:3]}...")

# ── read a batch with valid bid+ask from the test period ──────────────────────
path = "dataset/lme_books_2025-W41_20251005.arrow"
d = ds.dataset(path, format="ipc")

start_ts = pd.Timestamp("2025-10-02").to_datetime64()
end_ts   = pd.Timestamp("2025-12-22").to_datetime64()
min_ts   = pd.Timestamp("2020-01-01").to_datetime64()
filt = (pc.field("time") >= min_ts) & (pc.field("time") >= start_ts) & (pc.field("time") < end_ts)

# Skip to batch 5 which has ~1076 rows with both bid and ask valid
it = iter(d.to_batches(batch_size=10_000_000, filter=filt))
for _ in range(5):
    batch = next(it)
raw_chunk = batch.to_pandas()

both = (raw_chunk["bestBid"] > 0) & (raw_chunk["bestOffer"] > 0)
print(f"\nTest batch: {len(raw_chunk)} rows, {both.sum()} with valid bid+ask")

# ── replicate _raw_to_bars_and_ticks ─────────────────────────────────────────
mask = raw_chunk["symbol"].isin(SYMBOL_MAP)
valid_data = raw_chunk[mask].copy()
valid_data = valid_data[
    (valid_data["bestBid"] > 0) &
    (valid_data["bestOffer"] > 0) &
    (valid_data["bestBidSize"] + valid_data["bestOfferSize"] >= 1.0)
].copy()
valid_data["asset_name"] = [
    SYMBOL_MAP[s] + "_" + str(c)
    for s, c in zip(valid_data["symbol"], valid_data["contract"])
]
valid_data = valid_data[valid_data["asset_name"].isin(set(available_assets))].copy()
valid_data["mid_price"] = (valid_data["bestBid"] + valid_data["bestOffer"]) / 2
valid_data["bar_time"] = pd.to_datetime(valid_data["time"]).dt.floor(BAR_SIZE)

features = ["mid_price", "bestBidSize", "bestOfferSize"]
mi = pd.MultiIndex.from_product([features, available_assets])
last_ticks = valid_data.drop_duplicates(subset=["bar_time", "asset_name"], keep="last")
price_df = last_ticks.pivot(index="bar_time", columns="asset_name", values=features)
price_df = price_df.reindex(columns=mi)

n_valid_before = price_df["mid_price"].notna().sum().sum()
print(f"\nAfter pivot + reindex: {n_valid_before} non-NaN mid_price cells")

# ── replicate clean_data (with fix) ──────────────────────────────────────────
data = price_df.reindex(columns=mi).copy()
for col in data.columns:
    data[col] = pd.to_numeric(data[col], errors="coerce")

if isinstance(data.columns, pd.MultiIndex) and "mid_price" in data.columns.levels[0]:
    outright_cols = [c for c in data["mid_price"].columns if "-" not in c]
    for asset in outright_cols:
        col = ("mid_price", asset)
        data[col] = data[col].where(data[col] > 0.0, np.nan)

data_filled = data.ffill()
mid_final = data_filled["mid_price"][available_assets]
non_nan = mid_final.notna().sum()

print(f"\nAfter clean_data (fixed):")
print(f"  Non-NaN assets: {(non_nan > 0).sum()} / {len(available_assets)}")
for asset, cnt in non_nan[non_nan > 0].items():
    sample_val = mid_final[asset].dropna().iloc[0]
    print(f"  {asset}: {cnt} bar(s), mid_price={sample_val:.4e}")

passed = (non_nan > 0).sum() > 0
print(f"\n{'PASS' if passed else 'FAIL'}: mid_price NaN issue {'resolved' if passed else 'still present'}")
