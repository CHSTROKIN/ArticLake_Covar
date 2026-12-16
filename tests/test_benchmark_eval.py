"""Tests for the library-backed benchmark evaluation module."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Load the module directly so the tests do not need torch / the full package.
_PATH = Path(__file__).resolve().parents[1] / "src/artic_lake/evaluation/benchmark.py"
_spec = importlib.util.spec_from_file_location("benchmark_eval", _PATH)
bench = importlib.util.module_from_spec(_spec)
sys.modules["benchmark_eval"] = bench
_spec.loader.exec_module(bench)


def _random_spd(n, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, n))
    return a @ a.T + 0.5 * np.eye(n)


# ---------------------------------------------------------------- weights
def test_unlimited_matches_closed_form():
    s = _random_spd(8)
    inv = np.linalg.inv(s)
    expected = inv.sum(1) / inv.sum()
    np.testing.assert_allclose(bench.min_variance_weights(s, "unlimited"), expected, atol=1e-6)


@pytest.mark.parametrize("seed", range(5))
def test_long_only_constraints_and_optimality(seed):
    s = _random_spd(10, seed)
    w = bench.min_variance_weights(s, "long_only")
    assert w.min() >= -1e-8 and abs(w.sum() - 1) < 1e-6
    # no random feasible portfolio beats the optimum
    rng = np.random.default_rng(seed)
    for _ in range(200):
        z = rng.dirichlet(np.ones(10))
        assert w @ s @ w <= z @ s @ z + 1e-9


def test_short_only_is_mirror_of_long_only():
    s = _random_spd(6)
    np.testing.assert_allclose(
        bench.min_variance_weights(s, "short_only"), -bench.min_variance_weights(s, "long_only")
    )


def test_long_short_gross_leverage():
    s = _random_spd(10, 3)
    w = bench.min_variance_weights(s, "long_short", max_leverage=1.2)
    assert abs(w.sum() - 1) < 1e-6 and np.abs(w).sum() <= 1.2 + 1e-6


def test_dead_assets_get_zero_weight_and_non_psd_is_repaired():
    s = _random_spd(5)
    s[0, :] = s[:, 0] = 0.0  # dead asset
    s[1, 2] = s[2, 1] = 50.0  # makes the matrix indefinite
    w = bench.min_variance_weights(s, "long_only")
    assert w[0] == 0.0 and abs(w.sum() - 1) < 1e-6 and np.all(np.isfinite(w))


# ---------------------------------------------------------------- losses
def test_qlike_zero_at_truth_and_equals_twice_gaussian_kl():
    s = _random_spd(6, 1)
    h = _random_spd(6, 2)
    assert abs(bench.qlike_loss(s, s)) < 1e-6
    # QLIKE(H, S) = 2 * KL( N(0,S) || N(0,H) )
    n = 6
    kl = 0.5 * (np.trace(np.linalg.solve(h, s)) - n
                + np.linalg.slogdet(h)[1] - np.linalg.slogdet(s)[1])
    assert bench.qlike_loss(h, s) == pytest.approx(2 * kl, rel=1e-6)


def test_elementwise_losses_match_numpy():
    p, t = _random_spd(5, 4), _random_spd(5, 5)
    mask = ~np.eye(5, dtype=bool)
    assert bench.frobenius_loss(p, t) == pytest.approx(np.sqrt(((p - t) ** 2).sum()))
    assert bench.offdiag_rmse(p, t) == pytest.approx(np.sqrt(((p - t)[mask] ** 2).mean()))
    assert bench.offdiag_mae(p, t) == pytest.approx(np.abs((p - t)[mask]).mean())


# ---------------------------------------------------------------- tests
def test_dm_detects_better_forecast_and_not_equal_ones():
    rng = np.random.default_rng(0)
    base = rng.gamma(2.0, size=500)
    _, stat, p = bench.diebold_mariano(base, base + 0.3 + rng.normal(0, 0.5, 500))
    assert stat < 0 and p < 0.01
    _, _, p_null = bench.diebold_mariano(base, base + rng.normal(0, 0.5, 500))
    assert p_null > 0.01


def _synthetic_records(t=300, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    quality = {"good": 0.0, "also_good": 0.02, "bad": 0.8}
    for i in range(t):
        common = rng.gamma(2.0)
        for name, q in quality.items():
            rows.append({"sample_idx": i, "strategy": name,
                         "cov_qlike": common + q + rng.normal(0, 0.3) ** 2,
                         "port_var": common + q + rng.random() / 10, "port_sq_ret": common + rng.random(), "port_ret": rng.normal()})
        for name in ("ground_truth", "equal_weight"):
            rows.append({"sample_idx": i, "strategy": name, "port_var": common + 0.5,
                         "port_sq_ret": common, "port_ret": rng.normal()})
    return pd.DataFrame(rows)


def test_mcs_excludes_clearly_inferior_model(tmp_path):
    rec = _synthetic_records()
    cfg = bench.StatConfig(reps=300, seed=1)
    res = bench.run_statistical_evaluation(rec, ["good", "also_good", "bad"], tmp_path, cfg, backend="python")
    mcs = res["mcs"]["cov_qlike"]
    assert mcs.loc["good", "in_mcs"] and not mcs.loc["bad", "in_mcs"]
    # oracle is never part of the comparison; equal_weight only on portfolio losses
    assert "ground_truth" not in res["mcs"]["port_var"].index
    assert "equal_weight" in res["mcs"]["port_var"].index
    assert (tmp_path / "per_sample_records.csv").exists()
    assert {"good", "ground_truth"} <= set(res["performance"].index)
    assert "MODEL CONFIDENCE SET" in bench.format_report(res, cfg.mcs_size)


def test_default_r_backend(tmp_path):
    import shutil
    if not shutil.which("Rscript"):
        pytest.skip("Rscript unavailable")
    rec = _synthetic_records()
    cfg = bench.StatConfig(reps=150, seed=1, block_size=4)
    res = bench.run_statistical_evaluation(
        rec, ["good", "also_good", "bad"], tmp_path, cfg, dm_reference="also_good"
    )
    assert res["mcs"]["cov_qlike"].loc["good", "in_mcs"]
    assert not res["mcs"]["cov_qlike"].loc["bad", "in_mcs"]
    assert "equal_weight" in res["mcs"]["port_var"].index
    assert "R MCS" in bench.format_report(res, cfg.mcs_size)
    panel = pd.read_csv(tmp_path / "losses_cov_qlike.csv")
    expected = bench.dm_table(panel[["good", "also_good", "bad"]], "also_good")
    actual = res["dm"]["cov_qlike"]
    assert set(actual.reference) == {"also_good"}
    np.testing.assert_allclose(actual.dm_stat, expected.dm_stat, rtol=1e-7)
