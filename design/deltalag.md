Here is the technical specification formatted according to your request, detailing the DeltaLag architecture based on the provided document.

## Technical Specification: DeltaLag Architecture

[cite_start]This architecture processes a time-window of length $L$ for a set of stocks $\mathcal{S}$ to dynamically discover and exploit lead-lag structures[cite: 28, 135]. [cite_start]We assume an input feature dimension $F$ and a maximum lag hyperparameter $l_{max}$[cite: 147, 185].

### 1. Temporal Encoding Layer
[cite_start]The primary objective of this layer is to extract meaningful temporal patterns from raw price-volume sequences before determining lead-lag correlations[cite: 148].

* [cite_start]**Input Tensor:** $X_{u,t} \in \mathbb{R}^{L \times F}$ representing the feature matrix for target stock $u$ over rolling window $L$[cite: 147].
* [cite_start]**Feature Extraction:** A temporal encoder $f_\theta$ (e.g., an LSTM) transforms the raw sequences into a latent space[cite: 148].
    * [cite_start]**Hidden State ($X'_{u,t}$):** $X'_{u,t} = f_\theta(X_{u,t}) \in \mathbb{R}^{L \times N}$, where $N$ is the hidden dimension of the encoder[cite: 149, 150].

---

### 2. Sparsified Cross-Attention for Lead-Lag Detection
[cite_start]This module dynamically identifies the top-$k$ leading stocks and their pair-specific optimal lag values on a daily basis, without relying on precomputed statistical graphs[cite: 144, 195].

* **Query Generation (Target Stock):**
    * [cite_start]Extract the embedding from the final timestep: $h_{u,t}^{(L)} = X'_{u,t}[L-1, :] \in \mathbb{R}^{1 \times N}$[cite: 154].
    * [cite_start]Compute the query vector using a learnable weight matrix $W^Q \in \mathbb{R}^{N \times N}$: $q_{u,t} = (h_{u,t}^{(L)}W^Q)^T \in \mathbb{R}^{1 \times N}$[cite: 179, 180].
* **Key Generation (Candidate Leaders):**
    * [cite_start]For all other stocks $v \in \mathcal{S} \setminus \{u\}$, extract the embeddings corresponding to the last $l_{max}$ timesteps[cite: 182]. 
    * [cite_start]Transform them using a weight matrix $W^K$: $K_{v,t} = X'_{v,t}[L-l_{max}:L, :]W^K \in \mathbb{R}^{l_{max} \times N}$[cite: 183].
    * [cite_start]*Comment: Restricting attention to $l_{max}$ focuses the model on the most likely lag candidates, enhancing interpretability and efficiency[cite: 186].*
* **Attention Scoring & Selection:**
    * [cite_start]Calculate raw attention scores across different lags: $A_{u,v,t} = q_{u,t}K_{v,t}^T \in \mathbb{R}^{1 \times l_{max}}$[cite: 187, 188].
    * [cite_start]Stack these scores into a single matrix $A_{u,t} \in \mathbb{R}^{(|\mathcal{S}|-1) \times l_{max}}$[cite: 190, 191].
    * [cite_start]Apply a $TopK$ operation to identify the highest $k$ scores and their positions $(i_m, j_m)$, determining the leading stocks and their optimal lag values $\tau = l_{max} - j_m$[cite: 194, 215].

---

### 3. Signal Construction and Prediction
[cite_start]Once relationships are identified, this layer constructs trading signals strictly using cross-asset dependencies to forecast the target stock's future returns[cite: 197, 201].

* **Lag-Aligned Feature Extraction:**
    * [cite_start]Retrieve the raw price-volume features of the top-$k$ leaders at their respective identified lagged time points: $z_{v_{i_m},u,t} = x_{v_{i_m}, t-\tau_{v_{i_m}\rightarrow u}} \in \mathbb{R}^F$[cite: 202, 204].
    * [cite_start]*Comment: Utilizing raw price-volume features instead of temporal embeddings yields superior economic performance and offers a clearer reflection of the cross-asset lead-lag effect[cite: 89, 403].*
* [cite_start]**Feature Aggregation:** * Compute an attention-weighted sum of these features using softmax-normalized scores: $z_{u,t} = \sum_{m=1}^k \frac{\exp(s_{v_{i_m},u})}{\sum_{m=1}^k \exp(s_{v_{i_m},u})} z_{v_{i_m},u,t} \in \mathbb{R}^F$[cite: 208, 209].
    * [cite_start]This ensures leaders with stronger relationships exert greater influence on the prediction[cite: 211, 212].
* **Prediction Output:**
    * [cite_start]Pass the aggregated features through a Multi-Layer Perceptron to predict the next-day return ratio: $\hat{r}_{u,t+1} = \text{MLP}(z_{u,t})$[cite: 213].

---

### 4. Loss Function: Monotonic Logistic Regression
[cite_start]To optimize for cross-sectional stock selection (correct ranking) rather than absolute return magnitude, the network minimizes a smooth pairwise ranking loss[cite: 225, 238].

* **Formulation:**
    [cite_start]$$L_{Mon} = \sum_{i=1}^N \sum_{j=1}^N \log(1 + \exp(-\tanh(\hat{r}_i - \hat{r}_j) \tanh(r_i - r_j)))$$ [cite: 239, 240]
* [cite_start]**Rationale:** The hyperbolic tangent function ($\tanh$) serves as a differentiable transformation that captures relative ordering[cite: 238]. [cite_start]This log-sum-exp structure improves training stability and numerical optimization compared to standard pairwise ranking losses[cite: 235, 237, 242].

---

Would you like me to elaborate on the experimental baseline comparisons (such as the performance against `SelfLagNet` or `LagAll CorrGraph`) or provide details on any specific variable in this specification?