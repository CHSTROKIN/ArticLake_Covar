# ArticLake: Base Metal Correlation Estimator

ArticLake is a deep learning framework designed to estimate and predict correlation matrices for base metals. It leverages advanced architectures like Graph Transformers to capture the inherent structural relationships between different metals and their tenors, while handling asynchronous data using the Hayashi-Yoshida estimator.

## 🚀 Key Features

- **Advanced Deep Learning Models**:
    - **Graph Transformer**: A structure-aware model that explicitly encodes metal-tenor relationships using graph attention and hierarchical masks.
    - **Time-Series Transformer**: Standard attention-based architecture for capturing temporal dependencies.
    - **Simple NN**: Robust feedforward baseline for quick experimentation.
- **Financial Estimators**:
    - **Hayashi-Yoshida (HY) Estimator**: Handles asynchronous high-frequency data for unbiased correlation estimation.
    - **EWMA Baseline**: Classic Exponentially Weighted Moving Average for performance benchmarking.
- **Robust Pipeline**:
    - Automatic data fetching from Yahoo Finance.
    - Preprocessing with sliding windows and Cholesky-based decoders to ensure positive semi-definite (PSD) correlation matrices.
    - Full visualization suite for price history and correlation heatmaps.
- **Experiment Tracking**: Integrated with **Weights & Biases (W&B)** for monitoring training progress and comparing model versions.

## 🛠 Installation

### Prerequisites
- Python 3.10 or higher
- PyTorch 2.0+

### Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/CHSTROKIN/ArticLake_Covar.git
   cd ArticLake_Covar
   ```

2. Set up the backtest environment with Miniconda.

   ```bash
   conda create -n artic_lake_env -c conda-forge python=3.11 pip r-base r-forecast r-sandwich r-lmtest
   conda activate artic_lake_env
   Rscript -e 'install.packages("MCS", repos="https://cloud.r-project.org")'
   python -m pip install -e .
   ```

### Portfolio backtests

Run `python scripts/backtest_portfolio.py --help` for dataset and checkpoint options.
The default uses R for Diebold-Mariano and Model Confidence Set tests (MCS 0.2.1
or newer, Tmax). Python handles portfolio optimization, SPA and performance
summaries. The default summary compares strategies on shared samples.

Pass `--stat_backend python` to use the original CVXPY weights, NumPy losses
and per-strategy means, with statsmodels and arch for DM and MCS. This mode
requires only the Python dependencies. Add `--skip_stat_tests` to skip the
statistical evaluation. Both backends use aligned observations for each test.
Use separate `--stat_out_dir` directories to compare runs.

## 📈 Usage

### 1. Data Fetching & Analysis
Fetch high-frequency data and compute the initial Hayashi-Yoshida correlation matrix:
```bash
python scripts/fetch_data.py --interval 5m --period 1mo --output_dir data_metals --plot
```

### 2. Training Models
Train the Graph Transformer (or other models) on the fetched data:
```bash
python scripts/train.py --model GraphTransformer --window_size 100 --batch_size 32
```

**Available Models**: `SimpleNN`, `TimeSeriesTransformer`, `GraphTransformer`.

## 🏗 Architecture

### Graph Transformer
The core innovation is the Graph Transformer, which encodes the prior knowledge that:
- Same metal, different tenors -> High correlation.
- Same tenor, different metals -> Medium correlation.
- Different metal and tenor -> Lower correlation.

It uses an LSTM time encoder per asset, followed by learnable metal/tenor embeddings and a graph attention layer with structure-aware masking.

### Cholesky Decoder
To guarantee that predicted correlation matrices are valid (Positive Semi-Definite), the models output the lower triangular elements of a Cholesky factor $L$, forming the matrix as $C = LL^T$ (with normalization).

## 📁 Project Structure

```
.
├── artic_lake/             # Main package
│   ├── config/             # Pydantic settings and configurations
│   ├── scripts/            # Executable scripts (train, fetch)
│   ├── src/                # Source code
│   │   ├── data/           # Fetchers, processors, HY estimators
│   │   ├── models/         # NN architectures (GraphTransformer, etc.)
│   │   ├── training/       # Trainer logic and evaluation
│   │   └── visualization/  # Plotting utilities
│   └── tests/              # Unit tests
├── data_metals/            # Generated data and plots
├── notebooks/              # Research and exploration notebooks
└── README.md               # Project documentation
```

## 📊 Experiment Tracking
ArticLake uses Weights & Biases for experiment tracking. To enable, log in to your account:
```bash
wandb login
```
Logs include training/test loss, correlation heatmaps, and model comparisons against the EWMA baseline.

## 📄 License
This project is licensed under the MIT License - see the `LICENSE` file for details (if available).
