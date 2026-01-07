"""
Dual-branch model for handling both discrete (one-hot) and continuous features.

This module extends the ConditionalGraphTransformerConv to support:
- Branch A: One-hot features processed by pre-trained weights
- Branch B: Continuous features processed by a new MLP
- Feature fusion via concatenation or addition
"""
import torch
import torch.nn as nn
from torch import Tensor


class DualBranchSOGEncoder(nn.Module):
    """
    Dual-branch encoder for SOG features.
    
    Branch A: One-hot features (e.g., node types) -> uses pre-trained weights
    Branch B: Continuous features (e.g., fanin, fanout) -> new learnable MLP
    
    The outputs are fused via concatenation or addition.
    """
    
    def __init__(
        self,
        onehot_dim: int,           # Dimension of one-hot features (e.g., 11)
        continuous_dim: int,       # Dimension of continuous features (e.g., 2)
        hidden_dim: int,           # Output hidden dimension (e.g., 256)
        fusion_mode: str = 'concat',  # 'concat' or 'add'
        dropout: float = 0.1,
    ):
        """
        Args:
            onehot_dim: Dimension of one-hot encoded features
            continuous_dim: Dimension of continuous features
            hidden_dim: Target hidden dimension
            fusion_mode: How to fuse branches ('concat' or 'add')
            dropout: Dropout rate for continuous branch
        """
        super().__init__()
        self.onehot_dim = onehot_dim
        self.continuous_dim = continuous_dim
        self.hidden_dim = hidden_dim
        self.fusion_mode = fusion_mode
        
        # Branch A: One-hot features -> hidden_dim
        # This will be loaded from pre-trained model
        self.onehot_encoder = nn.Linear(onehot_dim, hidden_dim)
        
        # Branch B: Continuous features -> hidden_dim
        # This is newly initialized and trainable
        if fusion_mode == 'concat':
            # If concatenating, we need to project to smaller dim
            continuous_output_dim = hidden_dim // 2
        else:  # 'add'
            # If adding, both branches output to same dimension
            continuous_output_dim = hidden_dim
            
        self.continuous_encoder = nn.Sequential(
            nn.Linear(continuous_dim, continuous_output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(continuous_output_dim, continuous_output_dim),
        )
        
        # Fusion layer
        if fusion_mode == 'concat':
            # After concatenation, project back to hidden_dim
            self.fusion_proj = nn.Linear(
                hidden_dim + continuous_output_dim, 
                hidden_dim
            )
        else:  # 'add'
            # No projection needed for addition
            self.fusion_proj = None
    
    def forward(
        self,
        onehot_features: Tensor,      # (N, onehot_dim)
        continuous_features: Tensor,  # (N, continuous_dim)
    ) -> Tensor:
        """
        Forward pass through dual branches.
        
        Args:
            onehot_features: One-hot encoded features (N, onehot_dim)
            continuous_features: Continuous features (N, continuous_dim)
            
        Returns:
            Fused features (N, hidden_dim)
        """
        # Branch A: Process one-hot features
        onehot_embed = self.onehot_encoder(onehot_features)  # (N, hidden_dim)
        
        # Branch B: Process continuous features
        continuous_embed = self.continuous_encoder(
            continuous_features
        )  # (N, continuous_output_dim)
        
        # Fuse branches
        if self.fusion_mode == 'concat':
            # Concatenate and project
            fused = torch.cat([onehot_embed, continuous_embed], dim=-1)
            fused = self.fusion_proj(fused)  # (N, hidden_dim)
        else:  # 'add'
            # Element-wise addition
            fused = onehot_embed + continuous_embed  # (N, hidden_dim)
        
        return fused
    
    def load_onehot_encoder_weights(self, state_dict: dict, key: str):
        """
        Load pre-trained weights for the one-hot encoder.
        
        Args:
            state_dict: State dict from pre-trained model
            key: Key for the one-hot encoder weights (e.g., 'sog_lin_in_X')
        """
        if key + '.weight' in state_dict:
            self.onehot_encoder.weight.data = state_dict[key + '.weight']
            print(f"✅ Loaded one-hot encoder weights from '{key}.weight'")
        
        if key + '.bias' in state_dict:
            self.onehot_encoder.bias.data = state_dict[key + '.bias']
            print(f"✅ Loaded one-hot encoder bias from '{key}.bias'")


class DualBranchWrapper(nn.Module):
    """
    Wrapper that replaces the SOG encoder's input projection layer
    with a dual-branch encoder.
    
    This allows the rest of the pre-trained model to remain unchanged.
    """
    
    def __init__(
        self,
        backbone,                  # ConditionalGraphTransformerConv instance
        continuous_dim: int = 2,   # Number of continuous features
        fusion_mode: str = 'concat',
        dropout: float = 0.1,
    ):
        """
        Args:
            backbone: Pre-trained ConditionalGraphTransformerConv model
            continuous_dim: Number of continuous features (e.g., 2 for fanin/fanout)
            fusion_mode: How to fuse branches ('concat' or 'add')
            dropout: Dropout for continuous branch
        """
        super().__init__()
        self.backbone = backbone
        
        # Get dimensions from backbone
        original_sog_input_dim = backbone.sog_lin_in_X.in_features
        hidden_dim = backbone.sog_lin_in_X.out_features
        
        # Assume one-hot takes up most of the original input dimension
        # (e.g., if original is 13, and we add 2 continuous, then one-hot is 11)
        onehot_dim = original_sog_input_dim - continuous_dim
        
        # Create dual-branch encoder
        self.dual_branch_encoder = DualBranchSOGEncoder(
            onehot_dim=onehot_dim,
            continuous_dim=continuous_dim,
            hidden_dim=hidden_dim,
            fusion_mode=fusion_mode,
            dropout=dropout,
        )
        
        # Load pre-trained weights for one-hot branch
        self._load_pretrained_onehot_weights()
        
        # Store original layer for reference
        self.original_sog_lin_in_X = backbone.sog_lin_in_X
        
        print(f"✅ Created dual-branch encoder:")
        print(f"   - One-hot dim: {onehot_dim}")
        print(f"   - Continuous dim: {continuous_dim}")
        print(f"   - Hidden dim: {hidden_dim}")
        print(f"   - Fusion mode: {fusion_mode}")
    
    def _load_pretrained_onehot_weights(self):
        """
        Load the pre-trained weights from backbone.sog_lin_in_X
        into the one-hot branch.
        """
        # Copy weights from original sog_lin_in_X to one-hot encoder
        original_weight = self.backbone.sog_lin_in_X.weight.data
        original_bias = self.backbone.sog_lin_in_X.bias.data
        
        onehot_dim = self.dual_branch_encoder.onehot_dim
        
        # Take only the first onehot_dim columns (assuming one-hot features come first)
        self.dual_branch_encoder.onehot_encoder.weight.data = \
            original_weight[:, :onehot_dim].clone()
        self.dual_branch_encoder.onehot_encoder.bias.data = \
            original_bias.clone()
        
        print(f"✅ Transferred pre-trained weights to one-hot branch")
    
    def encode_sog(
        self,
        X_onehot: Tensor,       # One-hot features (M, onehot_dim)
        X_continuous: Tensor,   # Continuous features (M, continuous_dim)
        edge_index_sog: Tensor,
        edge_attr_sog: Tensor,
        y_condition: Tensor,
        batch_condition: Tensor,
    ):
        """
        Encode SOG graph with dual-branch architecture.
        
        Args:
            X_onehot: One-hot node features (M, onehot_dim)
            X_continuous: Continuous node features (M, continuous_dim)
            edge_index_sog: SOG edge indices
            edge_attr_sog: SOG edge attributes
            y_condition: Global condition features
            batch_condition: Batch assignment
            
        Returns:
            Encoded SOG node features (M, hidden_dim)
        """
        # Use dual-branch encoder instead of original sog_lin_in_X
        sog_X = self.dual_branch_encoder(X_onehot, X_continuous)
        
        # Continue with standard SOG encoding
        sog_edge_attr = self.backbone.sog_lin_in_E(edge_attr_sog)
        sog_y = self.backbone.sog_lin_in_y(y_condition)
        
        # Pass through SOG transformer layers
        for layer in self.backbone.sog_tf_layers:
            sog_X, sog_edge_attr, sog_y = layer(
                sog_X, edge_index_sog, sog_edge_attr, sog_y, batch_condition
            )
        
        return sog_X, sog_edge_attr, sog_y












