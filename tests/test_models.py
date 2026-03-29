"""Tests for models module."""

import pytest
import torch
import numpy as np

from src.models import SimpleNN, TimeSeriesTransformer, GraphTransformer, EWMABaseline, DCCGARCHBaseline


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


class TestDCCGARCHBaseline:
    """Tests for DCC-GARCH(1,1) baseline."""
    
    def test_fit_and_predict(self):
        np.random.seed(42)
        n_assets = 3
        T = 500
        returns = np.random.randn(T, n_assets) * 0.01
        
        model = DCCGARCHBaseline()
        model.fit(returns)
        
        x = torch.randn(4, 100, n_assets)
        out = model.predict(x)
        assert out.shape == (4, n_assets, n_assets)
    
    def test_correlation_properties(self):
        np.random.seed(42)
        n_assets = 2
        T = 300
        returns = np.random.randn(T, n_assets) * 0.01
        
        model = DCCGARCHBaseline()
        model.fit(returns)
        
        x = torch.randn(4, 100, n_assets)
        out = model.predict(x)
        
        # Check diagonal is 1
        diag = torch.diagonal(out, dim1=1, dim2=2)
        assert torch.allclose(diag, torch.ones_like(diag), atol=1e-5)
        
        # Check symmetry
        assert torch.allclose(out, out.transpose(1, 2), atol=1e-5)
    
    def test_unfitted_fallback(self):
        """Predict without fitting should fall back to sample correlation."""
        model = DCCGARCHBaseline()
        x = torch.randn(2, 50, 3)
        out = model.predict(x)
        assert out.shape == (2, 3, 3)
    
    def test_repr(self):
        model = DCCGARCHBaseline()
        assert "not fitted" in repr(model)
        
        returns = np.random.randn(200, 2) * 0.01
        model.fit(returns)
        assert "fitted" in repr(model)
