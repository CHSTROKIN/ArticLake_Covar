"""Library-backed evaluation for covariance-forecast backtests."""

from .benchmark import (  # noqa: F401
    StatConfig,
    correlation_losses,
    covariance_losses,
    diebold_mariano,
    format_report,
    min_variance_weights,
    model_confidence_set,
    performance_summary,
    portfolio_variance,
    qlike_loss,
    run_statistical_evaluation,
)
