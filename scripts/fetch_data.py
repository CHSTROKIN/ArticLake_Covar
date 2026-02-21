"""Data fetching script for ArticLake project."""

import argparse
import logging
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import MetalDataFetcher, HayashiYoshidaEstimator, CorrelationMatrix
from config.settings import DataFetcherConfig
from src.visualization import CorrelationPlotter, plot_subplot_prices

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main(args):
    """Main data fetching function."""
    # Config
    config = DataFetcherConfig(
        interval=args.interval,
        period=args.period,
        output_dir=Path(args.output_dir)
    )
    
    # Fetch data
    fetcher = MetalDataFetcher(config)
    prices = fetcher.get_merged_prices()
    
    logger.info(f"Fetched prices: {prices.shape}")
    logger.info(f"Assets: {list(prices.columns)}")
    
    # Compute HY correlation
    logger.info("Computing HY correlation matrix...")
    corr_matrix = HayashiYoshidaEstimator.compute_correlation(prices)
    
    # Save correlation matrix
    import pandas as pd
    corr_df = pd.DataFrame(corr_matrix, index=prices.columns, columns=prices.columns)
    corr_path = Path(args.output_dir) / "hy_correlation_matrix.csv"
    corr_df.to_csv(corr_path)
    logger.info(f"Saved correlation matrix: {corr_path}")
    
    # Plot correlation heatmap
    if args.plot:
        logger.info("Generating plots...")
        plotter = CorrelationPlotter()
        
        plotter.plot_correlation_heatmap(
            corr_matrix,
            title="HY Correlation Matrix",
            save_path=Path(args.output_dir) / "correlation_heatmap.png"
        )
        
        plotter.plot_price_history(
            prices,
            normalize=True,
            title="Relative Performance",
            save_path=Path(args.output_dir) / "price_comparison_normalized.png"
        )
        
        plot_subplot_prices(
            prices,
            save_path=Path(args.output_dir) / "price_history_subplots.png"
        )
        
        # Rolling correlation with Copper
        if 'Copper (Cu)' in prices.columns:
            rolling = CorrelationMatrix.compute_rolling(
                prices,
                window=100,
                asset_col='Copper (Cu)',
                other_cols=[c for c in prices.columns if c != 'Copper (Cu)']
            )
            rolling.to_csv(Path(args.output_dir) / "rolling_correlations.csv")
            
            plotter.plot_rolling_correlation(
                rolling,
                title="Rolling 5-Day Correlation with Copper",
                save_path=Path(args.output_dir) / "rolling_correlation_plot.png"
            )
        
        logger.info("Plots saved.")
    
    logger.info("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch metal price data")
    
    parser.add_argument("--interval", type=str, default="5m")
    parser.add_argument("--period", type=str, default="1mo")
    parser.add_argument("--output-dir", type=str, default="data_metals")
    parser.add_argument("--plot", action="store_true", default=True)
    
    args = parser.parse_args()
    main(args)
