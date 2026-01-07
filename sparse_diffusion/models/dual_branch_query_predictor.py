"""
Dual-branch query-based property prediction model.
Combines pre-trained one-hot features with new continuous features.
"""
import torch
import torch.nn as nn
from torch_geometric.nn import global_mean_pool

from sparse_diffusion.models.conditional_transformer_model import (
    ConditionalGraphTransformerConv
)
from sparse_diffusion.models.dual_branch_model import DualBranchWrapper


class DualBranchSOGFineTuningModel(nn.Module):
    """
    Fine-tuning model with dual-branch architecture.
    
    - Branch A: One-hot features (pre-trained)
    - Branch B: Continuous features (newly initialized)
    - Fuses both branches and applies query-based prediction
    """
    
    def __init__(
        self,
        backbone: ConditionalGraphTransformerConv,
        num_virtual_tokens: int,
        hidden_dim: int,
        edge_dim: int,
        continuous_dim: int = 2,
        fusion_mode: str = 'concat',
        prediction_out_dim: int = 1,
        dropout: float = 0.1,
    ):
        """
        Args:
            backbone: Pre-trained ConditionalGraphTransformerConv
            num_virtual_tokens: Number of learnable query tokens
            hidden_dim: Hidden dimension (dx)
            edge_dim: Edge feature dimension (de)
            continuous_dim: Number of continuous features (e.g., 2 for fanin/fanout)
            fusion_mode: 'concat' or 'add' for branch fusion
            prediction_out_dim: Output dimension for regression
            dropout: Dropout rate
        """
        super().__init__()
        self.num_virtual_tokens = num_virtual_tokens
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        
        # Wrap backbone with dual-branch encoder
        self.dual_branch_wrapper = DualBranchWrapper(
            backbone=backbone,
            continuous_dim=continuous_dim,
            fusion_mode=fusion_mode,
            dropout=dropout,
        )
        self.backbone = backbone
        
        # Learnable query tokens
        self.virtual_tokens = nn.Parameter(
            torch.randn(1, num_virtual_tokens, hidden_dim)
        )
        
        # Prediction head
        self.prediction_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, prediction_out_dim)
        )
    
    def forward(
        self,
        X_onehot,           # One-hot features (M, onehot_dim)
        X_continuous,       # Continuous features (M, continuous_dim)
        edge_index_sog,     # SOG edge indices
        edge_attr_sog,      # SOG edge attributes
        batch_condition,    # Batch assignment
    ):
        """
        Forward pass with dual-branch encoding.
        
        Args:
            X_onehot: One-hot node features (M, onehot_dim)
            X_continuous: Continuous node features (M, continuous_dim)
            edge_index_sog: SOG edge indices (2, E)
            edge_attr_sog: SOG edge attributes (E, edge_attr_dim)
            batch_condition: Batch assignment (M,)
            
        Returns:
            Predictions (batch_size, prediction_out_dim)
        """
        device = X_onehot.device
        
        # Determine batch size
        if batch_condition.numel() > 0:
            batch_size = batch_condition.max().item() + 1
        else:
            batch_size = 1
        
        # Create dummy y (required by backbone)
        dummy_y = torch.zeros(
            batch_size,
            self.backbone.sog_lin_in_y.in_features,
            device=device
        )
        
        # 1. Encode SOG graph with dual-branch architecture
        sog_X, sog_edge_attr, sog_y = self.dual_branch_wrapper.encode_sog(
            X_onehot=X_onehot,
            X_continuous=X_continuous,
            edge_index_sog=edge_index_sog,
            edge_attr_sog=edge_attr_sog,
            y_condition=dummy_y,
            batch_condition=batch_condition,
        )
        
        # 2. Prepare virtual tokens
        virtual_tokens_expanded = self.virtual_tokens.expand(batch_size, -1, -1)
        query_tokens = virtual_tokens_expanded.reshape(-1, self.hidden_dim)
        
        query_batch = torch.arange(
            batch_size, device=device
        ).repeat_interleave(self.num_virtual_tokens)
        
        # 3. Fuse information using cross-attention
        fused_query_tokens = self.backbone.cross_attn(
            nlst_x=query_tokens,
            sog_x=sog_X,
            nlst_batch=query_batch,
            sog_batch=batch_condition,
        )
        
        # 4. Process through decoder
        num_query_tokens = batch_size * self.num_virtual_tokens
        self_loop_index = torch.arange(
            num_query_tokens, device=device
        ).unsqueeze(0).repeat(2, 1)
        self_loop_attr = torch.zeros((num_query_tokens, self.edge_dim), device=device)
        
        fused_y = sog_y
        
        for layer in self.backbone.decoder_tf_layers:
            fused_query_tokens, _, fused_y = layer(
                fused_query_tokens,
                self_loop_index,
                self_loop_attr,
                fused_y,
                query_batch,
            )
        
        # 5. Aggregate and predict
        graph_representation = global_mean_pool(fused_query_tokens, query_batch)
        prediction = self.prediction_head(graph_representation)
        
        return prediction.squeeze(-1)

