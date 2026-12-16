"""Regression tests for time splits, selection and portfolio inputs."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch

from artic_lake.data import MIXED_ASSETS, OUTRIGHT_ASSETS, CacheManager, DataProcessor
from artic_lake.data.dataset import create_time_split_dataloaders
from artic_lake.data.reconstruction import build_reconstruction_matrix
from artic_lake.evaluation.benchmark import aligned_records
from artic_lake.evaluation.volatility import forecast_volatility, outright_returns
from artic_lake.models.variance_predictor import VariancePredictor
from artic_lake.training.trainer import Trainer


def split(cache, mixed, outright, **options):
    dates = dict(train_start="2025-01-01", train_end="2025-01-11",
                 test_start="2025-01-11", test_end="2025-01-13")
    return create_time_split_dataloaders(
        SimpleNamespace(data_path="test", max_tenors=4), DataProcessor(),
        cache, mixed, outright, **(dates | options)
    )


def test_walk_forward_and_cache_identity(monkeypatch):
    cache = CacheManager()
    key = Mock(wraps=cache.make_stream_key)
    monkeypatch.setattr(cache, "make_stream_key", key)
    monkeypatch.setattr(cache, "is_complete", lambda _: True)
    monkeypatch.setattr(cache, "iter_cached", lambda source, _: source)
    keys = set()
    for mixed, outright in [("ab", "cd"), ("ba", "cd"), ("ab", "dc")]:
        train, val, _ = split(cache, mixed, outright, n_splits=5, fold_idx=2)
        assert list(train) == list(val) == []
        train_args, val_args = [call.kwargs for call in key.call_args_list[-2:]]
        keys.add(CacheManager().make_stream_key(**train_args))
        assert train_args["end"] == val_args["start"] == "2025-01-05T00:00:00"
        assert val_args["end"] == "2025-01-07T00:00:00"
    assert len(keys) == 3


@pytest.mark.parametrize("options", [{"test_start": "2025-01-10"}, {"fold_idx": 0},
                                     {"fold_idx": 5}, {"n_splits": 0}])
def test_invalid_split(options):
    with pytest.raises(ValueError):
        split(CacheManager(), "ab", "cd", **options)


@pytest.mark.parametrize("horizon", [1, 2])
def test_target_covers_exactly_h_future_bars(horizon):
    mixed, outright = list(MIXED_ASSETS), list(OUTRIGHT_ASSETS)
    mapping = build_reconstruction_matrix(mixed, outright)
    index = pd.date_range("2025-01-01", periods=5, freq="min")
    prices = np.full((5, len(mixed)), 100.0)
    prices[:, 0] = [99, 100, 101, 102, 999]
    bars = pd.DataFrame(prices, index=index,
                        columns=pd.MultiIndex.from_product([["mid_price"], mixed]))
    ticks = pd.DataFrame({"mid_price": prices[:, 0], "asset_name": mixed[0]}, index=index)
    processor = DataProcessor(bar_size="1min", window_size=2, target_horizon=horizon)
    _, _, vol, start, end, times = processor.process_data(bars, ticks, mixed, outright, mapping)
    assert times == [index[2 + horizon]]
    assert start[0, 0] == 100
    assert end[0, 0] == 100 + horizon
    returns = np.array([100, 10000 / 101])[:horizon]
    assert vol[0, 0] == pytest.approx(np.sqrt(np.mean(returns**2)), rel=1e-5)


def test_outright_volatility_and_inactive_leg():
    x = torch.tensor([[[-0.05, 0.05], [0.0, 0.0], [0.05, -0.05]]])
    mapping = np.array([[1, 0], [1, 1]])
    returns = outright_returns(x, mapping)
    np.testing.assert_allclose(returns, outright_returns(x.unsqueeze(-1), mapping))
    np.testing.assert_allclose(returns.std(axis=0, ddof=1), [5, 0])
    realized = np.array([21, 22])
    historical = forecast_volatility("historical", x, returns, realized)
    np.testing.assert_allclose(historical, [5, 5])
    predictor = Mock()
    predictor.predict.return_value = torch.tensor([[3., 4.]])
    forecast = forecast_volatility("variance_predictor", x, returns, realized, predictor)
    np.testing.assert_allclose(forecast, [3, 1e-8])


def test_failed_samples_are_removed_for_all_strategies(caplog):
    records = pd.DataFrame({"sample_idx": [0, 0, 1, 1], "strategy": ["a", "b"] * 2,
                            "port_var": [1., np.nan, 2., 3.]})
    assert aligned_records(records).sample_idx.tolist() == [1, 1]
    assert "'b': 1" in caplog.text
    with pytest.raises(ValueError, match="No common"):
        aligned_records(records.iloc[:2])


@pytest.fixture
def trainer(monkeypatch):
    monkeypatch.setattr("artic_lake.training.trainer._warmup_numba", lambda **kw: None)
    model = torch.nn.Linear(2, 2, bias=False)
    model.weight.data.copy_(torch.eye(2))
    return Trainer(model, [], [], 2, use_wandb=False, device="cpu", criterion=torch.nn.MSELoss())


def test_selection_restores_best_before_single_test_pass(trainer, monkeypatch):
    calls = []

    def train_epoch():
        trainer.model.weight.data.fill_(trainer.epoch)
        return {"train_loss": 0.0}

    def evaluate(loader, split):
        calls.append((split, trainer.model.weight[0, 0].item()))
        return {f"{split}_loss": float(trainer.epoch)}

    monkeypatch.setattr(trainer, "train_epoch", train_epoch)
    monkeypatch.setattr(trainer, "evaluate", evaluate)
    result = trainer.train(epochs=2, test_loader=[])
    assert result["best_loss"] == 1.0
    assert calls == [("val", 1), ("val", 2), ("test", 1)]
    assert all("test_loss" not in row for row in result["history"])


def test_condition_number_and_invalid_batches(trainer):
    x = torch.diag_embed(torch.tensor([[1., 0.1], [1., 0.001]]))
    batch = (x, x, torch.ones(2, 2))
    metrics = trainer.evaluate([batch], "val")
    assert metrics["val_condition_number"] == pytest.approx(505)
    with pytest.raises(ValueError, match="No val samples"):
        trainer.evaluate([], "val")
    with pytest.raises(ValueError, match="No train samples"):
        trainer.train_epoch()
    x[0, 0, 1] = torch.nan
    with pytest.raises(ValueError, match="Non-finite"):
        trainer.evaluate([batch], "val")


def test_variance_predictor_cpu():
    model = VariancePredictor(
        n_metals=5, n_tenors=4, window_size=8, d_model=16, n_features=6, device="cpu"
    )
    out = model.predict(torch.randn(2, 8, len(MIXED_ASSETS), 6))
    assert out.shape == (2, len(OUTRIGHT_ASSETS))
    assert torch.isfinite(out).all() and (out > 0).all()
    assert "reconstruction" not in model.state_dict()


def test_volatility_scoring_weights_and_empty_batches():
    from scripts.train_variance import run_epoch

    model = torch.nn.Identity()
    target = torch.tensor([[1., 0.0005, 0.]])
    pred = target + torch.tensor([[1., 2., 100.]])
    batch = (pred, None, target)
    loss, rmse = run_epoch(model, [batch], torch.nn.MSELoss(), "cpu")
    assert loss == pytest.approx((1 + 0.1 * 4) / 1.1)
    assert rmse == pytest.approx(np.sqrt(2.5))
    with pytest.raises(ValueError, match="No usable"):
        run_epoch(model, [], torch.nn.MSELoss(), "cpu")
