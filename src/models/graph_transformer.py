"""Graph-aware Transformer model for structured correlation prediction."""

import torch
import torch.nn as nn
import math 
import torch_geometric.nn as pyg_nn

from .base import BaseModel, PSDDecoder


class GraphTransformer(BaseModel):
    """Graph-aware Transformer that encodes metal-tenor structure.

    Architecture:
        - LSTM time encoder per asset (now multi-feature compatible)
        - Learnable metal and tenor embeddings
        - Lag-Aware Lead-Lag Alignment
        - Graph-Aware Aggregation layer with structure-aware masking
        - PSD Decoder for robust correlation formulation
    """

    def __init__(
        self,
        n_metals: int,
        n_tenors: int,
        window_size: int,
        d_model: int = 128,
        n_head: int = 4,
        rank: int = 4,
        l_max: int = 12,
        n_features: int = 3,
        device: str = "cuda",
    ):
        """Initialize Graph Transformer model.

        Args:
            n_metals: Number of different metals
            n_tenors: Number of tenors per metal
            window_size: Input window size
            d_model: Model dimension
            n_head: Number of attention heads (unused in lag attention but preserved for compat)
            rank: Rank of factor loading matrix for PSD decoder
            l_max: Maximum lag frames for lead-lag alignment
            n_features: Number of features per asset
            device: Device for computation
        """
        self.n_metals = n_metals
        self.n_tenors = n_tenors
        self.n_assets = n_metals * n_tenors
        self.d_model = d_model
        self.n_head = n_head
        self.rank = rank
        self.l_max = l_max
        self.n_features = n_features

        super().__init__(self.n_assets, window_size, device)

    def _init_decoder(self):
        """Initialize encoder components and decoder."""
        # LSTM for time encoding per asset
        self.time_encoder = nn.LSTM(input_size=self.n_features, hidden_size=self.d_model, batch_first=True)

        # Learnable embeddings for metal and tenor
        self.metal_emb = nn.Embedding(self.n_metals, self.d_model)
        self.tenor_emb = nn.Embedding(self.n_tenors, self.d_model)

        # Build adjacency mask for graph attention and make it a trainable parameter
        self.adj_mask = nn.Parameter(self._build_adjacency_mask())
        
        # Non-linear MLP for aggregation
        self.agg_mlp = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, self.d_model)
        )

        self.gat = pyg_nn.GATConv(
            in_channels=self.d_model, 
            out_channels=self.d_model, 
            heads=self.n_head, 
            concat=False 
        )

        # Decoder: processes node embeddings to yield valid correlation matrix
        self.decoder = PSDDecoder(self.n_assets, self.d_model, self.rank)

    def _build_adjacency_mask(self) -> torch.Tensor:
        """Build adjacency-based attention mask.

        Returns:
            Attention mask where:
                - 0: same metal, same tenor (self)
                - 0: same metal, different tenors (strong connection)
                - -inf: different metals, same tenor (medium connection)
                - -inf: different metals, different tenors (weak connection)
        """
        mask = torch.zeros(self.n_assets, self.n_assets)

        for i in range(self.n_assets):
            for j in range(self.n_assets):
                m_i, t_i = i // self.n_tenors, i % self.n_tenors
                m_j, t_j = j // self.n_tenors, j % self.n_tenors

                if m_i == m_j and t_i == t_j:
                    mask[i, j] = 0.5 # Self
                elif m_i == m_j:
                    mask[i, j] = 0.0  # Same metal, different tenor (strong)
                elif t_i == t_j:
                    mask[i, j] = -0.5  # Same tenor, different metal (medium)
                else:
                    mask[i, j] = -1 # Different metal and tenor (weak)

        return mask

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input with graph-aware transformer.

        Args:
            x: Input tensor (batch, window, n_assets) or (batch, window, n_assets, n_features)

        Returns:
            Encoded representation (batch, n_assets, d_model)
        """
            
        b, t_win, n, f = x.shape

        # Encode each asset time series with LSTM
        # Reshape: (batch, window, n_assets, features) -> (batch * n_assets, window, features)
        x_reshaped = x.permute(0, 2, 1, 3).reshape(b * n, t_win, f)

        # H_all shape [B*N, L, D]
        H_all, _ = self.time_encoder(x_reshaped)
        H = H_all.reshape(b, n, t_win, self.d_model)

        # Add metal and tenor embeddings
        metal_ids = torch.arange(n, device=x.device) // self.n_tenors
        tenor_ids = torch.arange(n, device=x.device) % self.n_tenors

        m_emb = self.metal_emb(metal_ids)
        t_emb = self.tenor_emb(tenor_ids)
        node_emb = m_emb + t_emb # [N, D]

        # Add to H: [B, N, L, D] + [1, N, 1, D]
        H = H + node_emb.unsqueeze(0).unsqueeze(2)

        # Lag-Aware Alignment
        actual_l_max = min(self.l_max, t_win)
        Q = H[:, :, -1:, :] # [b, n, 1, D]
        K = H[:, :, -actual_l_max:, :] # [b, n, l_max, D]

        # Lead-Lag Attention score between Q_i and K_j
        Q_sq = Q.squeeze(2) # [b, n, d_model]
        
        # A_{i, j, \tau} = Q_i \cdot K_{j, \tau}
        A = torch.einsum('b i d, b j l d -> b i j l', Q_sq, K) / math.sqrt(self.d_model)
        
        # Softmax over l_max to find best lag alignment
        W = torch.softmax(A, dim=-1) # [b, n, n, actual_l_max]
        
        # Aligned Features: sum_tau W_{i, j, \tau} K_{j, \tau}
        Aligned = torch.einsum('b i j l, b j l d -> b i j d', W, K)

        # Non-linear projection
        Aligned_proj = self.agg_mlp(Aligned)

        # Graph-Aware Aggregation 
        mask = self.adj_mask[:n, :n] if n != self.n_assets else self.adj_mask
        adj_weights = torch.softmax(mask, dim=-1) # [N, N]
        
        # Node embeddings
        node_embeds = torch.einsum('i j, b i j d -> b i d', adj_weights, Aligned_proj)

        return node_embeds

    def __repr__(self) -> str:
        return (
            f"GraphTransformer("
            f"n_metals={self.n_metals}, "
            f"n_tenors={self.n_tenors}, "
            f"window_size={self.window_size}, "
            f"d_model={self.d_model}, "
            f"rank={self.rank}, "
            f"l_max={self.l_max})"
        )
