import torch
import torch.nn as nn
import math 
import torch_geometric.nn as pyg_nn

from .base import BaseModel, PSDDecoder

class GraphAttention(BaseModel):
    """Graph-aware Attention that encodes metal-tenor structure.

    Architecture:
        - LSTM time encoder per asset (now multi-feature compatible)
        - Learnable metal and tenor embeddings
        - Lag-Aware Lead-Lag Alignment
        - Graph Attention Network (GAT) layer with sparse structural connectivity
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
        """Initialize Graph Attention model.

        Args:
            n_metals: Number of different metals
            n_tenors: Number of tenors per metal
            window_size: Input window size
            d_model: Model dimension
            n_head: Number of attention heads for GAT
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
        self.time_encoder = nn.LSTM(input_size=self.n_features, hidden_size=self.d_model, batch_first=True, num_layers=2, dropout=0.2)

        # Learnable embeddings for metal and tenor
        self.metal_emb = nn.Embedding(self.n_metals, self.d_model)
        self.tenor_emb = nn.Embedding(self.n_tenors, self.d_model)

        # Non-linear MLP for aggregation
        self.agg_mlp = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, self.d_model)
        )

        # Graph Attention Network (GAT) to replace dense adjacency matrix
        # concat=False averages the multi-head attention to maintain d_model dimension
        edge_index, edge_type = self._build_dense_graph()
        self.register_buffer('edge_index', edge_index)
        self.register_buffer('edge_type', edge_type)

        self.edge_emb = nn.Embedding(4, self.d_model)

        self.gat = pyg_nn.GATv2Conv(
            in_channels=self.d_model, 
            out_channels=self.d_model, 
            heads=self.n_head, 
            concat=False,
            edge_dim=self.d_model
        )

        # Decoder: processes node embeddings to yield valid correlation matrix
        self.decoder = PSDDecoder(self.n_assets, self.d_model, self.rank)
        
        self.alpha_net = nn.Sequential(
            nn.Linear(self.d_model, self.d_model // 2),
            nn.ReLU(),
            nn.Linear(self.d_model // 2, 1),
            nn.Sigmoid()
        )

    def _build_dense_graph(self):
        edges = []
        edge_types = []
        
        for i in range(self.n_assets):
            for j in range(self.n_assets):
                m_i, t_i = i // self.n_tenors, i % self.n_tenors
                m_j, t_j = j // self.n_tenors, j % self.n_tenors

                edges.append([i, j])
                
                if m_i == m_j and t_i == t_j:
                    edge_types.append(0)
                elif m_i == m_j:
                    edge_types.append(1) 
                elif t_i == t_j:
                    edge_types.append(2)
                else:
                    edge_types.append(3) 

        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_type = torch.tensor(edge_types, dtype=torch.long)
        return edge_index, edge_type

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input with graph-aware Attention.

        Args:
            x: Input tensor (batch, window, n_assets, n_features)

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

        # --- Lag-Aware Alignment ---
        actual_l_max = min(self.l_max, t_win)
        Q = H[:, :, -1:, :] # [b, n, 1, D]
        K = H[:, :, -actual_l_max:, :] # [b, n, l_max, D]

        # Lead-Lag Attention score between Q_i and K_j
        Q_sq = Q.squeeze(2) # [b, n, d_model]
        A = torch.einsum('b i d, b j l d -> b i j l', Q_sq, K) / math.sqrt(self.d_model)
        
        # Softmax over l_max to find best lag alignment [N, N, D]
        W = torch.softmax(A, dim=-1) # [b, n, n, actual_l_max]
        
        # Aligned Features: sum_tau W_{i, j, \tau} K_{j, \tau}
        Aligned = torch.einsum('b i j l, b j l d -> b i j d', W, K)

        # Non-linear projection
        Aligned_proj = self.agg_mlp(Aligned) # [B, N, N, D]

        # --- PyG GATv2 with Edge Attributes ---
        node_features = Aligned_proj.mean(dim=2) 
        x_gnn = node_features.reshape(b * n, self.d_model)

        # Batch expanding edge_index
        num_edges = self.edge_index.size(1)
        edge_index_batched = self.edge_index.repeat(1, b) 
        offset = (torch.arange(b, device=x.device).repeat_interleave(num_edges)) * n
        edge_index_batched = edge_index_batched + offset
        
        # Get edge feature embeddings and repeat for Batch
        # Map categorical labels (0,1,2,3) to d_model dimensional feature vectors
        edge_attr_batched = self.edge_emb(self.edge_type.repeat(b))

        # Pass x, edge_index and edge_attr
        node_embeds_gnn = self.gat(x_gnn, edge_index_batched, edge_attr=edge_attr_batched)
        
        node_embeds_gnn = node_embeds_gnn + x_gnn

        node_embeds = node_embeds_gnn.reshape(b, n, self.d_model)

        return node_embeds

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._zscore_normalize(x)
        
        node_embeds = self._encode(x) # [B, N, D]
        
        raw_corr = self.decoder(node_embeds) # [B, N, N]
        
        # b, n, _ = node_embeds.shape
        # global_state = node_embeds.mean(dim=1) # [B, D]
        # alpha = self.alpha_net(global_state).unsqueeze(-1) # [B, 1, 1]
        
        # I = torch.eye(n, device=x.device).unsqueeze(0).expand(b, n, n)
        
        # final_corr = (1.0 - alpha) * raw_corr + alpha * I
        
        # final_corr = final_corr * (1 - I) + I
        
        return raw_corr
    
    def __repr__(self) -> str:
        return (
            f"GraphAttention("
            f"n_metals={self.n_metals}, "
            f"n_tenors={self.n_tenors}, "
            f"window_size={self.window_size}, "
            f"d_model={self.d_model}, "
            f"n_head={self.n_head}, "
            f"rank={self.rank}, "
            f"l_max={self.l_max})"
        )
