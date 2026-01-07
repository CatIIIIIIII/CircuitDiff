"""
Graph Property Prediction Model
Based on GraphTransformerConv but with a regression head for property prediction.
"""
import torch
import torch.nn as nn
from torch import Tensor
import torch_geometric.nn as pyg_nn

from sparse_diffusion import utils
from sparse_diffusion.models.conv_transformer_model import XEyTransformerLayer


class GraphPropertyPredictor(nn.Module):
    """
    Graph Transformer for property prediction (area, power, slack).
    
    Architecture:
    1. Input projection layers
    2. Stacked XEyTransformerLayer (graph transformer layers)
    3. Global pooling to get graph-level representation
    4. Regression head for property prediction
    """
    
    def __init__(
        self,
        n_layers: int,
        input_dims: utils.PlaceHolder,
        hidden_dims: dict,
        num_properties: int = 3,  # area, power, slack
        dropout: float = 0.1,
        sn_hidden_dim: int = 0,
        pooling: str = "mean",  # "mean", "add", "max"
        use_dual_branch: bool = False,  # Enable dual-branch for discrete + continuous features
        num_continuous_features: int = 2,  # Number of continuous features (e.g., fanin, fanout)
        continuous_hidden_dim: int = 64,  # Hidden dimension for continuous branch
        fusion_method: str = "concat",  # "concat" or "add"
    ):
        super().__init__()
        self.n_layers = n_layers
        self.num_properties = num_properties
        self.dropout = dropout
        self.pooling = pooling
        self.use_dual_branch = use_dual_branch
        self.num_continuous_features = num_continuous_features
        self.fusion_method = fusion_method
        
        # Input projection layers
        if use_dual_branch:
            # Dual branch mode: discrete features use pre-trained weights (11-dim)
            # Continuous features use a new branch
            discrete_dim = input_dims.X - num_continuous_features  # e.g., 11 for SOG
            self.lin_in_X = nn.Linear(discrete_dim + sn_hidden_dim, hidden_dims["dx"])
            
            # Continuous branch for continuous features
            self.continuous_branch = nn.Sequential(
                nn.Linear(num_continuous_features, continuous_hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(continuous_hidden_dim, continuous_hidden_dim),
                nn.ReLU(),
            )
            
            # Fusion layer to combine discrete and continuous features
            if fusion_method == "concat":
                # Concatenation: project to hidden_dim
                self.fusion_layer = nn.Sequential(
                    nn.Linear(hidden_dims["dx"] + continuous_hidden_dim, hidden_dims["dx"]),
                    nn.LayerNorm(hidden_dims["dx"]),
                )
            elif fusion_method == "add":
                # Addition: project continuous to hidden_dim, then add
                self.fusion_layer = nn.Sequential(
                    nn.Linear(continuous_hidden_dim, hidden_dims["dx"]),
                    nn.LayerNorm(hidden_dims["dx"]),
                )
            else:
                raise ValueError(f"Unknown fusion_method: {fusion_method}")
        else:
            # Single branch mode: all features together
            self.lin_in_X = nn.Linear(
                input_dims.X + sn_hidden_dim, hidden_dims["dx"]
            )
            self.continuous_branch = None
            self.fusion_layer = None
        
        self.lin_in_E = nn.Linear(input_dims.E, hidden_dims["de"])
        self.lin_in_y = nn.Linear(input_dims.y, hidden_dims["dy"])
        
        # Stacked Transformer layers
        # All layers have last_layer=True to keep y updated
        self.tf_layers = nn.ModuleList([
            XEyTransformerLayer(
                dx=hidden_dims["dx"],
                de=hidden_dims["de"],
                dy=hidden_dims["dy"],
                n_head=hidden_dims["n_head"],
                dim_ffX=hidden_dims["dim_ffX"],
                dim_ffE=hidden_dims["dim_ffE"],
                dim_ffy=hidden_dims.get("dim_ffy", 128),
                dropout=dropout,
                last_layer=True,  # Always update y for property prediction
            )
            for i in range(n_layers)
        ])
        
        # Graph-level pooling and regression head
        self.graph_pooling = self._get_pooling_fn(pooling)
        
        # Regression head: combine node, edge, and global features
        # After pooling: X_pooled (dx), E_pooled (de), y (dy)
        combined_dim = hidden_dims["dx"] + hidden_dims["de"] + hidden_dims["dy"]
        
        self.regression_head = nn.Sequential(
            nn.Linear(combined_dim, hidden_dims["dy"]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims["dy"], hidden_dims["dy"] // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims["dy"] // 2, num_properties),
        )
        
    def _get_pooling_fn(self, pooling):
        if pooling == "mean":
            return pyg_nn.global_mean_pool
        elif pooling == "add":
            return pyg_nn.global_add_pool
        elif pooling == "max":
            return pyg_nn.global_max_pool
        else:
            raise ValueError(f"Unknown pooling: {pooling}")
    
    def forward(self, X, edge_attr, edge_index, y, batch, continuous_features=None):
        """
        Args:
            X: (N, input_dims.X) - node features (discrete features in dual-branch mode)
            edge_attr: (M, input_dims.E) - edge features
            edge_index: (2, M) - edge indices
            y: (bs, input_dims.y) - global features
            batch: (N,) - batch assignment for nodes
            continuous_features: (N, num_continuous_features) - continuous features (optional, for dual-branch)
            
        Returns:
            predictions: (bs, num_properties) - predicted properties
        """
        # Input projection
        if self.use_dual_branch and continuous_features is not None:
            # Dual branch mode: process discrete and continuous features separately
            # Process discrete features (X)
            X_discrete = self.lin_in_X(X)
            
            # Process continuous features
            X_continuous = self.continuous_branch(continuous_features)
            
            # Fuse branches
            if self.fusion_method == "concat":
                X = self.fusion_layer(torch.cat([X_discrete, X_continuous], dim=-1))
            else:  # "add"
                X_continuous_proj = self.fusion_layer(X_continuous)
                X = X_discrete + X_continuous_proj
        else:
            # Single branch mode: process all features together
            X = self.lin_in_X(X)
        
        edge_attr = self.lin_in_E(edge_attr)
        y = self.lin_in_y(y)
        
        # Transformer layers
        for layer in self.tf_layers:
            X, edge_attr, y = layer(X, edge_index, edge_attr, y, batch)
        
        # Global pooling to get graph-level representations
        # Pool node features
        X_pooled = self.graph_pooling(X, batch)  # (bs, dx)
        
        # Pool edge features
        edge_batch = batch[edge_index[0]]
        E_pooled = self.graph_pooling(edge_attr, edge_batch)  # (bs, de)
        
        # Combine all graph-level features
        graph_repr = torch.cat([X_pooled, E_pooled, y], dim=-1)  # (bs, dx+de+dy)
        
        # Regression head
        predictions = self.regression_head(graph_repr)  # (bs, num_properties)
        
        return predictions
    
    def get_embeddings(self, X, edge_attr, edge_index, y, batch):
        """
        Get graph embeddings without the regression head.
        Useful for visualization and analysis.
        """
        # Input projection
        X = self.lin_in_X(X)
        edge_attr = self.lin_in_E(edge_attr)
        y = self.lin_in_y(y)
        
        # Transformer layers
        for layer in self.tf_layers:
            X, edge_attr, y = layer(X, edge_index, edge_attr, y, batch)
        
        # Global pooling
        X_pooled = self.graph_pooling(X, batch)
        edge_batch = batch[edge_index[0]]
        E_pooled = self.graph_pooling(edge_attr, edge_batch)
        
        # Combined graph embedding
        graph_repr = torch.cat([X_pooled, E_pooled, y], dim=-1)
        
        return graph_repr

