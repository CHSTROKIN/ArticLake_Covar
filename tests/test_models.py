"""Tests for models module."""

import pytest
import torch
import numpy as np

from src.models import SimpleNN, TimeSeriesTransformer, GraphTransformer, EWMABaseline


class TestSimpleNN:
    """Tests for SimpleNN model."""
    
    def test_init(self):
        model = SimpleNN(n_assets=3, window_size=100)
        assert model.n_assets == 3
        assert model.window_size == 100
    
    def test_forward(self):
        model = SimpleNN(n_assets=3, window_size=50)
        x = torch.randn(8, 50, 3)  # Batch, window, assets
        out = model(x)
        assert out.shape == (8, 3, 3)


class TestTimeSeriesTransformer:
    """Tests for TimeSeriesTransformer model."""
    
    def test_init(self):
        model = TimeSeriesTransformer(n_assets=3, window_size=100)
        assert model.n_assets == 3
    
    def test_forward(self):
        model = TimeSeriesTransformer(n_assets=3, window_size=50)
        x = torch.randn(8, 50, 3)
        out = model(x)
        assert out.shape == (8, 3, 3)


class TestGraphTransformer:
    """Tests for GraphTransformer model."""
    
    def test_init(self):
        model = GraphTransformer(n_metals=2, n_tenors=3, window_size=50)
        assert model.n_metals == 2
        assert model.n_tenors == 3
        assert model.n_assets == 6
    
    def test_forward(self):
        model = GraphTransformer(n_metals=2, n_tenors=3, window_size=50)
        x = torch.randn(8, 50, 6)
        out = model(x)
        assert out.shape == (8, 6, 6)


class TestEWMABaseline:
    """Tests for EWMA baseline."""
    
    def test_predict(self):
        baseline = EWMABaseline(alpha=0.94)
        x = torch.randn(8, 50, 3)
        out = baseline.predict(x)
        assert out.shape == (8, 3, 3)
    
    def test_correlation_properties(self):
        baseline = EWMABaseline()
        x = torch.randn(4, 100, 2)
        out = baseline.predict(x)
        # Check diagonal is 1
        diag = torch.diagonal(out, dim1=1, dim2=2)
        assert torch.allclose(diag, torch.ones_like(diag), atol=1e-5)
