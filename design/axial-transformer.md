
## 1. Input Processing & Temporal Encoding
The input `x` has the shape **$[B, T, N, F]$**, where:
* $B$: Batch size
* $T$: Window size (lookback period)
* $N$: Number of assets (Metals $\times$ Tenors)
* $F$: Number of features (e.g., price, volume)

### Step: LSTM Feature Extraction
The model flattens the assets into the batch dimension to process each asset's history independently.
* **Reshape:** $[B \times N, T, F]$
* **LSTM Output ($H$):** $[B \times N, T, d_{model}]$
* **Final Hidden State ($Q$):** Takes the last time step: $[B, N, d_{model}]$

---

## 2. The Pairwise Axial Mechanism
This is the "brain" of the model. Instead of just looking at assets individually, it builds a **$N \times N$ grid** to model how every asset relates to every other asset.

### Step A: Cross-Attention over Time
The model calculates how the "Current State" of Asset $i$ relates to the "History" of Asset $j$.
* **Query ($Q_{proj}$):** $[B, N, d_{model}]$ (Current state of all assets)
* **Key/Value ($K, V$):** $[B, N, L_{max}, d_{model}]$ (History of all assets + Positional Encoding)
* **Attention Matrix ($W$):** $[B, N, N, L_{max}]$ 
    > *Logic: For every pair $(i, j)$, which time step $l$ in asset $j$'s history is most relevant to asset $i$ today?*
* **Context Matrix ($Z$):** $[B, N, N, d_{model}]$ 
    > Produced by `einsum('b i j l, b j l d -> b i j d')`.



### Step B: Axial Transformers
To ensure global consistency, the model runs Transformers across the rows and columns of this $N \times N$ grid.
1.  **Row Transformer:** Processes $[B \cdot N, N, d_{model}]$. Assets in the same row "talk" to each other.
2.  **Column Transformer:** Processes $[B \cdot N, N, d_{model}]$. Assets in the same column "talk" to each other.
* **Final Output ($Z$):** $[B, N, N, d_{model}]$

---

## 3. Mathematical PSD Guarantee
This is the most critical part of the code. A correlation matrix must be symmetric and all eigenvalues must be non-negative.

### Step A: The Unconstrained Matrix ($A$)
The `decoder_mlp` reduces the feature dimension to 1:
* **$A$:** $[B, N, N]$ (This matrix can be anything—random, negative, etc.)

### Step B: The Gramian Method
The model computes $Cov = A \cdot A^T$.
* **Formula:** $cov = \text{torch.bmm}(A, A.transpose(1, 2))$
* **Result:** $[B, N, N]$
* **Why?** In linear algebra, any matrix multiplied by its transpose ($AA^T$) is automatically **Symmetric Positive Semi-Definite**.

### Step C: Shrinkage & Normalization
To ensure the matrix is "Strictly Positive Definite" (invertible) and has $1.0$ on the diagonal (a correlation matrix requirement):
1.  **Shrinkage:** $cov = (1-\alpha)cov + \alpha I$. This adds a tiny bit of "identity" to ensure no zero-eigenvalues.
2.  **Correlation Conversion:**
    $$\text{corr}_{ij} = \frac{\text{cov}_{ij}}{\sqrt{\text{cov}_{ii} \cdot \text{cov}_{jj}}}$$
* **Final Output:** $[B, N, N]$ where $\text{diag}=1$ and values are in $[-1, 1]$.

---

## Summary Table of Matrix Sizes

| Component | Input Shape | Output Shape | Purpose |
| :--- | :--- | :--- | :--- |
| **Input $x$** | $[B, T, N, F]$ | - | Raw time-series data |
| **LSTM ($H$)** | $[B \cdot N, T, F]$ | $[B, N, T, d_{model}]$ | Extract temporal patterns |
| **Query ($Q$)** | $[B, N, d_{model}]$ | $[B, N, d_{model}]$ | Current asset state |
| **Context ($Z$)** | Pairwise calculation | $[B, N, N, d_{model}]$ | Relational features between all asset pairs |
| **Decoder $A$** | $[B, N, N, d_{model}]$ | $[B, N, N]$ | The "Latent Factor" matrix |
| **Final Corr** | $[B, N, N]$ | $[B, N, N]$ | Valid Correlation Matrix (PSD) |

## Key Strengths of this Architecture
1.  **Lagged Attention:** By adding `lag_pe` to $K$ and $V$, the model understands *when* a past event happened, not just *that* it happened.
2.  **Axial Processing:** It treats the asset-asset relationship as a 2D image, which is much more efficient than a flat $N^2$ transformer.
3.  **Physical Correctness:** Unlike a simple MLP that might predict a correlation of $2.0$ or a non-symmetric matrix, this model's output is always a mathematically valid correlation matrix.