"""Backtester module for evaluating correlation trading strategies."""

import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class Backtester:
    """Backtester for correlation-based trading strategies.
    
    Tests strategies based on predicted correlation matrices,
    such as pairs trading or portfolio diversification.
    """
    
    def __init__(
        self,
        initial_capital: float = 100000.0,
        transaction_cost: float = 0.001,
        correlation_threshold: float = 0.7
    ):
        """Initialize backtester.
        
        Args:
            initial_capital: Starting capital
            transaction_cost: Cost per trade as fraction of notional
            correlation_threshold: Threshold for triggering trades
        """
        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.correlation_threshold = correlation_threshold
        
        self.results = {}
    
    def generate_signals(
        self,
        predicted_corr: np.ndarray,
        asset_names: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Generate trading signals from correlation predictions.
        
        Args:
            predicted_corr: Predicted correlation matrix
            asset_names: List of asset names
            
        Returns:
            DataFrame with trading signals
        """
        n_assets = predicted_corr.shape[0]
        
        if asset_names is None:
            asset_names = [f"Asset_{i}" for i in range(n_assets)]
        
        signals = pd.DataFrame(0.0, columns=asset_names, index=asset_names)
        
        # Generate signals: long low-correlation pairs, short high-correlation pairs
        for i in range(n_assets):
            for j in range(i + 1, n_assets):
                corr = predicted_corr[i, j]
                
                if corr > self.correlation_threshold:
                    # High correlation: expect mean reversion
                    signals.iloc[i, j] = -1  # Short the spread
                    signals.iloc[j, i] = -1
                elif corr < -self.correlation_threshold:
                    # Negative correlation: diversification opportunity
                    signals.iloc[i, j] = 1  # Long both
                    signals.iloc[j, i] = 1
        
        return signals
    
    def run_backtest(
        self,
        prices: pd.DataFrame,
        predicted_corrs: np.ndarray,
        window_size: int = 100
    ) -> Dict:
        """Run backtest on historical data.
        
        Args:
            prices: Historical price data
            predicted_corrs: Predicted correlation matrices over time
            window_size: Window for each prediction
            
        Returns:
            Dictionary with backtest results
        """
        n_steps = len(predicted_corrs)
        capital = self.initial_capital
        capital_history = [capital]
        returns = []
        
        for t in range(n_steps):
            # Get signals for this time step
            signals = self.generate_signals(predicted_corrs[t], prices.columns.tolist())
            
            # Calculate portfolio return
            # Simple strategy: equal weight on all signals
            portfolio_return = 0.0
            
            # Apply transaction costs
            transaction_costs = 0.0
            
            capital *= (1 + portfolio_return - transaction_costs)
            capital_history.append(capital)
            returns.append(portfolio_return)
        
        # Calculate metrics
        returns = np.array(returns)
        
        self.results = {
            "final_capital": capital,
            "total_return": (capital - self.initial_capital) / self.initial_capital,
            "sharpe_ratio": self._sharpe_ratio(returns),
            "max_drawdown": self._max_drawdown(capital_history),
            "capital_history": capital_history,
            "returns": returns
        }
        
        return self.results
    
    def _sharpe_ratio(self, returns: np.ndarray, risk_free_rate: float = 0.02) -> float:
        """Calculate Sharpe ratio.
        
        Args:
            returns: Array of returns
            risk_free_rate: Annual risk-free rate
            
        Returns:
            Sharpe ratio
        """
        if len(returns) == 0 or np.std(returns) == 0:
            return 0.0
        
        excess_returns = returns - risk_free_rate / 252  # Daily
        return np.sqrt(252) * np.mean(excess_returns) / np.std(excess_returns)
    
    def _max_drawdown(self, capital_history: List[float]) -> float:
        """Calculate maximum drawdown.
        
        Args:
            capital_history: List of capital values
            
        Returns:
            Maximum drawdown
        """
        capital = np.array(capital_history)
        running_max = np.maximum.accumulate(capital)
        drawdown = (capital - running_max) / running_max
        return np.min(drawdown)
    
    def evaluate_model_predictions(
        self,
        model: torch.nn.Module,
        test_data: torch.Tensor,
        prices: pd.DataFrame,
        device: str = "cuda"
    ) -> Dict:
        """Evaluate model on test data with backtest.
        
        Args:
            model: Trained model
            test_data: Test data tensor
            prices: Historical prices
            device: Device for computation
            
        Returns:
            Dictionary with evaluation metrics
        """
        model.eval()
        
        with torch.no_grad():
            predictions = model(test_data.to(device)).cpu().numpy()
        
        # Run backtest on predictions
        results = self.run_backtest(prices, predictions)
        
        # Calculate prediction accuracy
        # Compare predicted vs realized correlations
        # This would need actual realized correlations as ground truth
        
        return results


def create_rolling_predictions(
    model: torch.nn.Module,
    prices: pd.DataFrame,
    window_size: int,
    stride: int = 1,
    device: str = "cuda"
) -> np.ndarray:
    """Create rolling predictions for backtesting.
    
    Args:
        model: Trained model
        prices: Price data
        window_size: Window size for input
        stride: Stride for rolling window
        device: Device for computation
        
    Returns:
        Array of predicted correlation matrices
    """
    from data.processor import DataProcessor
    
    model.eval()
    
    # Compute returns
    returns = np.log(prices / prices.shift(1)).fillna(0).values
    
    predictions = []
    
    for i in range(window_size, len(returns), stride):
        window = returns[i - window_size:i]
        window_tensor = torch.tensor(window, dtype=torch.float32).unsqueeze(0).to(device)
        
        with torch.no_grad():
            pred = model(window_tensor).cpu().numpy().squeeze()
        
        predictions.append(pred)
    
    return np.array(predictions)
