# Data Pipeline Fix: Ground Truth Volatility Misalignment

## Problem Discovered

The backtest results showed **DCC-GARCH performing better than ground_truth**, which is logically impossible. This indicated a fundamental data alignment issue in the pipeline.

### Root Cause

The ground truth covariance matrix was being constructed using data from **two different time periods**:

```python
# Previous (INCORRECT) code:
hist_vol = np.std(price_returns_np, axis=0, ddof=0)  # Volatility from HISTORICAL WINDOW
hist_vol = np.clip(hist_vol, a_min=1e-8, a_max=None)
true_corr_mat = y_i.cpu().numpy()  # Correlation from TARGET PERIOD (future data)
D = np.diag(hist_vol)
true_cov = D @ true_corr_mat @ D  # MIX of past volatility + future correlation!
```

**Timeline visualization:**
```
┌─────────────────────────────────┬─────────────────────────────────────┐
│ Historical Window (window_size) │ Target Period (target_horizon)      │
│ X_data (past returns)           │ Y_data (future HY correlation)     │
└─────────────────────────────────┴─────────────────────────────────────┘
        ↓                                  ↓
    hist_vol (volatility)         hy_correlation (correlation)
        ↓                                  ↓
        └──────────────────┬───────────────┘
                           ↓
                    true_cov (MISALIGNED!)
```

### Why DCC-GARCH Performed Better

DCC-GARCH uses:
- Returns from the **same historical window** 
- Computes both correlation AND volatility from the **same time period**

So while it's predicting the wrong time period (past instead of future), at least it's **internally consistent**. The ground truth wasn't consistent, making DCC-GARCH appear superior.

---

## Solution Implemented

Modified the data pipeline to compute and return the **target period's volatility** alongside the correlation:

### Changes Made

#### 1. **src/data/processor.py** - `process_data()` method

Changed from computing correlation only to computing volatility from the covariance matrix:

```python
# NEW: Compute covariance, extract volatility
hy_cov = HayashiYoshidaEstimator.compute_covariance(...)
hy_cov = HayashiYoshidaEstimator.make_psd(hy_cov)
hy_corr = HayashiYoshidaEstimator.covariance_to_correlation(hy_cov)

# Extract target period's volatility from covariance diagonal
target_vol = np.sqrt(np.maximum(np.diag(hy_cov), 1e-12))

# Return V_data (volatilities) along with X_data and Y_data
return np.array(X_data, dtype=np.float32), np.array(Y_data, dtype=np.float32), timestamps, np.array(V_data, dtype=np.float32)
```

#### 2. **src/data/dataset.py** - `StreamingCorrelationDataset.__iter__()`

Updated to yield 3 values instead of 2:

```python
# OLD: yield torch.tensor(x), torch.tensor(y)
# NEW:
yield torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), torch.tensor(v, dtype=torch.float32)
```

#### 3. **scripts/backtest_portfolio.py** - Main loop

Use target period's volatility to construct ground truth covariance:

```python
for batch_x, batch_y, batch_v in tqdm(test_loader):
    # ...
    # Use target period's volatility instead of historical volatility
    target_vol = v_i.cpu().numpy()
    target_vol = np.clip(target_vol, a_min=1e-8, a_max=None)
    
    # Construct true covariance from aligned data
    D = np.diag(target_vol)
    true_cov = D @ true_corr_mat @ D  # NOW: past volatility + target volatility ✓
```

#### 4. **scripts/train.py** & **src/training/trainer.py**

Updated all dataloader iterations to unpack 3 values:

```python
# Training epoch
for X, Y, _ in pbar:  # V is not used during training
    # ... training code ...

# Evaluation loop
for X, Y, _ in self.test_loader:
    # ... evaluation code ...
```

---

## Expected Impact

After this fix:

1. **Ground truth covariance should now be computed correctly**
   - Both volatility and correlation from the same target period
   - Proper benchmark for comparison

2. **DCC-GARCH baseline will likely perform worse relative to ground truth**
   - It was only appearing good due to data alignment issues
   - Now its true (limited) predictive power will show

3. **GraphTransformer and other models** 
   - Should show more realistic performance relative to ground truth
   - Better diagnostic of whether they're truly learning dynamic relationships

---

## Testing the Fix

### Quick Test
```bash
python test_data_pipeline.py
```

This will verify that the dataloader correctly returns 3 values (X, Y, V).

### Full Backtest
```bash
python scripts/backtest_portfolio.py --use_graph_transformer --use_dcc_garch --use_ewma
```

Look for:
- Ground truth should have **lower** risk (Mean Var) and comparable returns vs classical baselines
- DCC-GARCH risk should increase relative to ground truth
- Mode collapse diagnostic should still show if the model isn't learning

### Validation Checks
When reviewing results:
1. `ground_truth` Mean Var should be ≤ most classical baselines
2. DCC-GARCH should NOT be better than ground truth
3. Frob/RMSE errors should still indicate prediction quality

---

## Technical Details

### Volatility Extraction from Covariance
The Hayashi-Yoshida estimator returns a covariance matrix. We extract volatility from its diagonal:
- Diagonal elements = variances (σ²)  
- Volatility = √(variance) = √(σ²) = σ

This is numerically stable with a floor at 1e-12 to avoid division-by-zero issues.

### Data Shapes
- **batch_x**: (B, window_size, n_assets) or (B, window_size, n_assets, n_features)
- **batch_y**: (B, n_assets, n_assets) - Correlation matrices
- **batch_v**: (B, n_assets) - Volatility vectors

---

## Files Modified

- `src/data/processor.py` - Returns volatility
- `src/data/dataset.py` - Yields volatility  
- `scripts/backtest_portfolio.py` - Uses target period volatility
- `scripts/train.py` - Handles 3-value unpacking
- `src/training/trainer.py` - Updated all loops for 3-value unpacking

---

## Commit

```
Fix data pipeline: use target period volatility instead of historical volatility in ground truth covariance

Previously, the backtest was mixing data from different time periods:
- Correlation matrices computed from target period (future) tick data
- Volatility computed from historical window (past) returns

This caused DCC-GARCH to perform better than ground truth, which is impossible.
```

Commit hash: `d5bd319`
