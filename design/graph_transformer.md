## Technical Specification: DeltaLag with PSD Constraints

This architecture processes a time-window of length $L$ for $M$ metals, each with $K$ tenors, resulting in $N = M \times K$ total nodes. We assume a batch size $B$ and a feature dimension $F$.

### 1. Core Encoding Layer: Lag-Aware Alignment
The primary objective of this layer is to mitigate the **Epps Effect** by automatically identifying the optimal lag $\tau$ between node $i$ and node $j$ where the cross-correlation is maximized.

* **Input Tensor:** $X \in \mathbb{R}^{B \times N \times L \times F}$ (e.g., returns, volume, bid-ask spread).
* **Feature Extraction:** A shared sequence model (e.g., LSTM or Mamba) maps $X$ to a latent space.
    * **Hidden State ($H$):** $[B, N, L, D]$, where $D$ is the hidden dimension.
* **Query-Key Generation:**
    * **Query ($Q$):** Captures the current state (last time step) of each node. Shape: $[B, N, 1, D]$.
    * **Key ($K$):** Captures the historical states over a maximum lag window $l_{max}$. Shape: $[B, N, l_{max}, D]$.
* **Lead-Lag Attention Scoring:**
    * Compute the dot-product between $Q$ and $K$ across all node pairs.
    * **Score Tensor:** $[B, N, N, l_{max}]$. This represents the association strength between node $i$ and node $j$ at lag $\tau$.
* **Output Tensor (Aligned Features):** $[B, N, N, F]$.
    * **Mechanism:** For every pair $(i, j)$, features are extracted using either a **Top-k selection** or a **Softmax-weighted average** across the $l_{max}$ dimension based on the scores.



### 2. Graph-Aware Aggregation Layer
After aligning the features, we aggregate information based on the graph topology (Line Graph for tenors + learned cross-metal edges).

* **Input Tensor:** `Aligned_Features` $[B, N, N, F]$ and `Adj_Matrix` $[B, N, N]$ (dynamic Top-k or pre-defined Line Graph).
* **Message Passing:** A Graph Convolutional (GCN) or Graph Attention (GAT) process.
    * For node $i$, aggregate neighbor $j$’s aligned features:
      $$m_i = \sum_{j \in \mathcal{N}(i)} \text{Adj}_{ij} \cdot \text{MLP}(\text{Aligned\_Features}_{i,j})$$
* **Multi-head Aggregation:** Utilizes multi-head attention to capture dynamics across different frequency components.
* **Output Tensor (Node Embeddings):** $[B, N, D_{out}]$. These represent the comprehensive market state per node, accounting for both lag effects and graph topology.

### 3. Risk-Control Decoding Layer (PSD Decoder)
This layer maps deep learning embeddings to a **Positive Semi-Definite (PSD)** correlation matrix, ensuring financial validity.

* **Input Tensor:** `Node_Embeddings` $[B, N, D_{out}]$.
* **Low-Rank Factorization:**
    * To ensure stability for large $N$, we predict a **Factor Loading Matrix** $W$.
    * $W = \text{Linear}(\text{Node\_Embeddings})$. Shape: $[B, N, r]$, where $r \ll N$.
* **Covariance Construction:**
    * $\hat{\Sigma} = WW^\top + \text{diag}(\sigma^2)$.
    * *Mathematical Property:* Since any $AA^\top$ is inherently positive semi-definite, $\hat{\Sigma}$ is guaranteed to be PSD.
* **Correlation Matrix Derivation ($\hat{R}$):**
    * Let $D = \text{diag}(\hat{\Sigma})^{-1/2}$ be the normalization matrix.
    * $\hat{R} = D \hat{\Sigma} D$.
* **Output Tensor:** `Correlation_Matrix` $[B, N, N]$. The result is a matrix with unit diagonals ($1$s) that is mathematically valid for portfolio optimization.



---

### Summary of Algorithm Pipeline

1.  **Input ($B, N, L, F$):** 5-minute bar data for $M$ metals and $K$ tenors.
2.  **Encoder:** Learns optimal alignment lags $\tau_{ij}$ and outputs aligned feature tensors.
3.  **Graph Layer:** Aggregates information across the Line Graph (intra-metal) and dynamic edges (inter-metal).
4.  **PSD Decoder:** Generates factor loadings to construct a valid correlation matrix $\hat{R}$.
5.  **Optimization:** Minimize the **Frobenius Norm Loss** between $\hat{R}$ and the Ground Truth (e.g., the **Hayashi–Yoshida Estimator**).

> **Outcome:** This design solves **inaccuracy** caused by the Epps effect through the Lag-Aware Encoder, and solves **non-usability** (invalid matrices) through the PSD Decoder.
