"""Graph-aware Transformer model for structured correlation prediction."""

import torch
import torch.nn as nn

from .base import BaseModel, CholeskyDecoder


class GraphTransformer(BaseModel):
    """Graph-aware Transformer that encodes metal-tenor structure.
    
    Architecture:
        - LSTM time encoder per asset
        - Learnable metal and tenor embeddings
        - Graph attention layer with structure-aware masking
        - Cholesky decoder
    
    The model explicitly encodes the prior that:
        - Same metal, different tenors -> high correlation
        - Same tenor, different metals -> medium correlation
        - Different metal and tenor -> lower correlation
    """
    
    def __init__(
        self,
        n_metals: int,
        n_tenors: int,
        window_size: int,
        d_model: int = 32,
        n_head: int = 4,
        device: str = "cuda"
    ):
        """Initialize Graph Transformer model.
        
        Args:
            n_metals: Number of different metals
            n_tenors: Number of tenors per metal
            window_size: Input window size
            d_model: Model dimension
            n_head: Number of attention heads
            device: Device for computation
        """
        self.n_metals = n_metals
        self.n_tenors = n_tenors
        self.n_assets = n_metals * n_tenors
        self.d_model = d_model
        self.n_head = n_head
        
        super().__init__(self.n_assets, window_size, device)
    
    def _init_decoder(self):
        """Initialize encoder components and decoder."""
        # LSTM for time encoding per asset
        self.time_encoder = nn.LSTM(
            input_size=1,
            hidden_size=self.d_model,
            batch_first=True
        )
        
        # Learnable embeddings for metal and tenor
        self.metal_emb = nn.Embedding(self.n_metals, self.d_model)
        self.tenor_emb = nn.Embedding(self.n_tenors, self.d_model)
        
        # Graph attention layer
        self.graph_attention = nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=self.n_head,
            batch_first=True
        )
        
        # Build adjacency mask for graph attention
        self.register_buffer('adj_mask', self._build_adjacency_mask())
        
        # Decoder: processes all node features concatenated
        self.decoder = CholeskyDecoder(self.n_assets, self.d_model * self.n_assets)
    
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
                    mask[i, j] = 0.0  # Self
                elif m_i == m_j:
                    mask[i, j] = 0.0  # Same metal, different tenor (strong)
                elif t_i == t_j:
                    mask[i, j] = -1.0  # Same tenor, different metal (medium)
                else:
                    mask[i, j] = -5.0  # Different metal and tenor (weak)
        
        return mask
    
    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input with graph-aware transformer.
        
        Args:
            x: Input tensor (batch, window, n_assets)
            
        Returns:
            Encoded representation (batch, n_assets * d_model)
        """
        batch_size = x.shape[0]
        
        # Encode each asset time series with LSTM
        # Reshape: (batch, window, n_assets) -> (batch * n_assets, window, 1)
        x_reshaped = x.permute(0, 2, 1).reshape(batch_size * self.n_assets, self.window_size, 1)
        
        _, (h_n, _) = self.time_encoder(x_reshaped)
        node_features = h_n.squeeze(0).reshape(batch_size, self.n_assets, self.d_model)
        
        # Add metal and tenor embeddings
        metal_ids = torch.arange(self.n_assets, device=x.device) // self.n_tenors
        tenor_ids = torch.arange(self.n_assets, device=x.device) % self.n_tenors
        
        m_emb = self.metal_emb(metal_ids)
        t_emb = self.tenor_emb(tenor_ids)
        
        node_features = node_features + m_emb + t_emb
        
        # Apply graph attention
        nodes_out, _ = self.graph_attention(
            node_features, node_features, node_features,
            attn_mask=self.adj_mask
        )
        
        # Flatten for decoder
        nodes_flat = nodes_out.reshape(batch_size, -1)
        
        return nodes_flat
    
    def __repr__(self) -> str:
        return (
            f"GraphTransformer("
            f"n_metals={self.n_metals}, "
            f"n_tenors={self.n_tenors}, "
            f"window_size={self.window_size}, "
            f"d_model={self.d_model}, "
            f"n_head={self.n_head})"
        )
