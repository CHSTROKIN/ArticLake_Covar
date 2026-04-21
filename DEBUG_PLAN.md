# Debug Plan: DCC-GARCH Still Outperforms Ground Truth

## Problem
After the volatility fix, DCC-GARCH risk (5.221553e-08) is **still better** than ground truth (5.949005e-08), which is impossible.

## Root Cause Analysis

### Hypothesis 1: Volatility Extraction Timing
In `processor.py`, volatility is extracted:
```python
hy_cov = HayashiYoshidaEstimator.compute_covariance(...)
hy_cov = HayashiYoshidaEstimator.make_psd(hy_cov)  # ← This reshapes the matrix!
target_vol = np.sqrt(np.maximum(np.diag(hy_cov), 1e-12))
```

**Issue**: `make_psd()` performs eigendecomposition reconstruction which can alter the diagonal (variances). The extracted volatility might not match the variance used in `covariance_to_correlation()`.

**Fix**: Extract volatility BEFORE `make_psd()`:
```python
hy_cov = HayashiYoshidaEstimator.compute_covariance(...)
target_vol = np.sqrt(np.maximum(np.diag(hy_cov), 1e-12))  # Extract BEFORE make_psd
hy_cov = HayashiYoshidaEstimator.make_psd(hy_cov)
hy_corr = HayashiYoshidaEstimator.covariance_to_correlation(hy_cov)
```

### Hypothesis 2: Data Not Flowing Correctly
The volatility might not be reaching the backtest correctly. Need to verify:
- Is `batch_v` being unpacked properly in backtest loop?
- Are the volatility values reasonable (not NaN or zeros)?
- Is target_vol actually being used in `true_cov` calculation?

### Hypothesis 3: DCC-GARCH Still Getting Lucky
Even with target volatility, if DCC-GARCH is:
1. Using historical window returns to fit
2. Predicting historical window correlations
3. Then these are being combined with target volatility
4. This mismatch could still cause DCC-GARCH to "fit" better by accident

**Better fix**: DCC-GARCH should use historical volatility, not target volatility.

## Implementation Steps

1. **Fix volatility extraction timing** (src/data/processor.py)
   - Move volatility extraction BEFORE make_psd()

2. **Add debug logging** (scripts/backtest_portfolio.py)
   - Print target_vol for first sample
   - Print ground_truth covariance[0,0] and DCC-GARCH covariance[0,0]
   - Verify they're using same volatility

3. **Reconsider the model comparison logic**
   - Ground truth should use target period data (correlation + volatility)
   - DCC-GARCH should use historical data (correlation + volatility)
   - This way we're comparing apples-to-apples

4. **Rerun backtest** with fixes and verify:
   - Ground truth risk ≤ DCC-GARCH risk
   - All baseline risks are ≥ ground truth

## Expected Outcome
After fix, ground truth should show:
- Lower or equal risk vs DCC-GARCH
- DCC-GARCH will likely perform worse because it predicts past, not future
- More meaningful ranking of models by actual prediction quality
