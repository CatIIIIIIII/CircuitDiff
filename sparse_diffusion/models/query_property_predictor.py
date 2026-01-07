import torch
import torch.nn as nn
from torch_geometric.nn import global_mean_pool

from sparse_diffusion.models.conditional_transformer_model import ConditionalGraphTransformerConv


class SOGFineTuningModel(nn.Module):
    """
    Fine-tuning model for SOG property prediction based on a pre-trained
    ConditionalGraphTransformerConv.

    This model implements 'Method 2': It uses the SOG encoder from the
    pre-trained model and introduces learnable 'virtual tokens' that act as
    queries to extract relevant information from the SOG features via
    cross-attention.
    
    Dual-Branch Architecture:
    When use_dual_branch=True, the model uses two parallel branches:
    - Branch A: Processes discrete one-hot features using pre-trained weights
    - Branch B: New network for continuous features (fanin, fanout, etc.)
    - Features are fused via concatenation or addition before encoder layers
    """
    def __init__(
        self,
        backbone: ConditionalGraphTransformerConv,
        num_virtual_tokens: int,
        hidden_dim: int,
        edge_dim: int,
        prediction_out_dim: int = 1,
        dropout: float = 0.1,
        use_dual_branch: bool = False,
        num_continuous_features: int = 2,
        continuous_hidden_dim: int = 64,
        fusion_method: str = "concat",  # "concat" or "add"
        use_nlst_encoder: bool = True,  # Whether to use NLST encoder before cross-attention
        use_decoder_layers: bool = False,  # Whether to use decoder layers after cross-attention
    ):
        """
        Args:
            backbone (ConditionalGraphTransformerConv): The pre-trained model instance.
            num_virtual_tokens (int): The number of learnable query tokens to use.
            hidden_dim (int): The hidden dimension (dx) of the backbone model.
            edge_dim (int): The edge feature dimension (de) of the backbone model.
            prediction_out_dim (int): The output dimension for the regression task.
            dropout (float): Dropout rate for the prediction head.
            use_dual_branch (bool): Whether to use dual-branch architecture for discrete+continuous features.
            num_continuous_features (int): Number of continuous features (e.g., 2 for fanin+fanout).
            continuous_hidden_dim (int): Hidden dimension for continuous feature branch.
            fusion_method (str): How to fuse branches - "concat" or "add".
            use_nlst_encoder (bool): Whether to use NLST encoder before cross-attention.
            use_decoder_layers (bool): Whether to use decoder layers after cross-attention.
        """
        super().__init__()
        self.backbone = backbone
        self.num_virtual_tokens = num_virtual_tokens
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        self.use_dual_branch = use_dual_branch
        self.fusion_method = fusion_method
        self.use_nlst_encoder = use_nlst_encoder
        self.use_decoder_layers = False

        # ========== Dual Branch Components ==========
        if self.use_dual_branch:
            # Branch B: New network for continuous features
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
                    nn.Linear(hidden_dim + continuous_hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                )
            elif fusion_method == "add":
                # Addition: project continuous to hidden_dim, then add
                self.fusion_layer = nn.Sequential(
                    nn.Linear(continuous_hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                )
            else:
                raise ValueError(f"Unknown fusion_method: {fusion_method}")
            
            print(f"[Dual Branch] Initialized continuous branch: {num_continuous_features} -> {continuous_hidden_dim}")
            print(f"[Dual Branch] Fusion method: {fusion_method}")
        
        # Print architecture configuration
        print(f"[Architecture] use_nlst_encoder={use_nlst_encoder}, use_decoder_layers={use_decoder_layers}")
        if use_nlst_encoder:
            print(f"  → Virtual tokens through NLST encoder (nlst_tf_layers: 9 layers)")
        else:
            print(f"  → Virtual tokens directly to cross-attention")
        
        if use_decoder_layers:
            print(f"  → Fused tokens through decoder (decoder_tf_layers: 9 layers)")
        else:
            print(f"  → Fused tokens directly to prediction head (SKIPPING decoder layers)")

        # These are the learnable "query" tokens that will act as a proxy for the NLST graph
        # Shape: (1, num_virtual_tokens, hidden_dim) to allow for easy batch expansion
        self.virtual_tokens = nn.Parameter(
            torch.randn(1, self.num_virtual_tokens, self.hidden_dim)
        )
        
        # Learnable global feature 'y' for SOG encoder
        # Shape: (1, sog_lin_in_y.in_features) to allow for easy batch expansion
        self.virtual_y = nn.Parameter(
            torch.randn(1, self.backbone.sog_lin_in_y.in_features)
        )
        
        # Learnable global feature 'y' for NLST encoder (used when use_nlst_encoder=True)
        # Shape: (1, nlst_lin_in_y.in_features) to allow for easy batch expansion
        self.virtual_nlst_y = nn.Parameter(
            torch.randn(1, self.backbone.nlst_lin_in_y.in_features)
        )

        # A simple MLP head for the final regression task
        # Note: nn.Linear defaults to bias=True, so bias terms are included
        self.prediction_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim // 2, bias=True),  # Explicit bias=True (default)
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, prediction_out_dim, bias=True),  # Explicit bias=True (default)
        )

    def forward(
        self,
        X_condition,      # SOG node features (discrete one-hot OR continuous features)
        edge_index_sog,   # SOG edge indices
        edge_attr_sog,    # SOG edge attributes
        batch_condition,  # SOG batch assignment
        X_continuous=None,  # Optional: continuous features for dual-branch mode
    ):
        """
        Forward pass for the fine-tuning task.

        Args:
            X_condition: SOG node features (M, condition_dims.X)
                - In single-branch mode: discrete one-hot features
                - In dual-branch mode: discrete one-hot features
            edge_index_sog: SOG edge indices (2, M_sog)
            edge_attr_sog: SOG edge attributes (M_sog, de)
            batch_condition: SOG batch assignment (M,)
            X_continuous: Optional continuous features (M, num_continuous_features)
                - Only used when use_dual_branch=True

        Returns:
            A tensor with shape (batch_size, prediction_out_dim) containing the predictions.
        """
        # Get batch size and device
        device = X_condition.device
        if batch_condition.numel() > 0:
            batch_size = batch_condition.max().item() + 1
        else:
            batch_size = 1  # Default to 1 if batch_condition is empty
        
        # Use learnable virtual global feature 'y' for SOG encoder
        # Expand from (1, dy) to (batch_size, dy)
        virtual_y_expanded = self.virtual_y.expand(batch_size, -1)  # (batch_size, sog_lin_in_y.in_features)

        # ========== Dual-Branch Processing ==========
        if self.use_dual_branch and X_continuous is not None:
            # Branch A: Process discrete one-hot features using pre-trained weights
            discrete_features = self.backbone.sog_lin_in_X(X_condition)  # (M, hidden_dim)
            
            # Branch B: Process continuous features using new network
            continuous_features = self.continuous_branch(X_continuous)  # (M, continuous_hidden_dim)
            
            # Fuse the two branches
            if self.fusion_method == "concat":
                # Concatenate and project
                combined = torch.cat([discrete_features, continuous_features], dim=-1)
                sog_X = self.fusion_layer(combined)  # (M, hidden_dim)
            elif self.fusion_method == "add":
                # Project continuous to hidden_dim and add
                continuous_projected = self.fusion_layer(continuous_features)  # (M, hidden_dim)
                sog_X = discrete_features + continuous_projected  # (M, hidden_dim)
        else:
            # Single-branch mode: use only discrete features (original behavior)
            sog_X = self.backbone.sog_lin_in_X(X_condition)
        
        # Continue with edge and global feature processing
        sog_edge_attr = self.backbone.sog_lin_in_E(edge_attr_sog)
        sog_y = self.backbone.sog_lin_in_y(virtual_y_expanded)

        # Process through SOG transformer layers
        for layer in self.backbone.sog_tf_layers:
            sog_X, sog_edge_attr, sog_y = layer(
                sog_X, edge_index_sog, sog_edge_attr, sog_y, batch_condition
            )
        # Now, sog_X contains the rich contextual features of the SOG graph.

        # 2. Prepare Virtual Tokens for the batch
        # Expand virtual tokens to match the current batch size
        virtual_tokens_expanded = self.virtual_tokens.expand(batch_size, -1, -1)
        # Flatten to fit the expected input shape for PyG layers: (N, C)
        # N here is batch_size * num_virtual_tokens
        query_tokens = virtual_tokens_expanded.reshape(-1, self.hidden_dim)

        # Create a batch assignment tensor for the virtual tokens
        # e.g., for batch_size=2, num_tokens=3 -> [0, 0, 0, 1, 1, 1]
        query_batch = torch.arange(batch_size, device=device).repeat_interleave(
            self.num_virtual_tokens
        )
        
        # 2.5. Optional: Process virtual tokens through NLST encoder
        if self.use_nlst_encoder:
            # Create self-loop edges for virtual tokens (needed by NLST encoder layers)
            num_query_tokens = batch_size * self.num_virtual_tokens
            self_loop_index = torch.arange(num_query_tokens, device=device).unsqueeze(0).repeat(2, 1)
            self_loop_attr = torch.zeros((num_query_tokens, self.edge_dim), device=device)
            
            # Use learnable virtual global feature 'y' for NLST encoder
            # Expand from (1, dy) to (batch_size, dy)
            virtual_nlst_y_expanded = self.virtual_nlst_y.expand(batch_size, -1)  # (batch_size, nlst_lin_in_y.in_features)
            # Process through input projection
            query_y = self.backbone.nlst_lin_in_y(virtual_nlst_y_expanded)  # (batch_size, nlst_lin_in_y.out_features)
            
            # Process through NLST transformer layers
            for layer in self.backbone.nlst_tf_layers:
                query_tokens, self_loop_attr, query_y = layer(
                    query_tokens,
                    self_loop_index,
                    self_loop_attr,
                    query_y,
                    query_batch,
                )
            # Now query_tokens are enriched by NLST encoder

        # 3. Fuse information using Cross-Attention
        # The virtual tokens are the 'query', and the SOG features are the 'key' and 'value'.
        # This is the key step where information is extracted from the SOG graph.
        fused_query_tokens = self.backbone.cross_attn(
            nlst_x=query_tokens,
            sog_x=sog_X,
            nlst_batch=query_batch,
            sog_batch=batch_condition,
        )

        # 4. Optional: Process fused tokens through the Decoder
        if self.use_decoder_layers:
            # The decoder layers will allow the virtual tokens to communicate with each other
            # via self-attention, further refining the extracted information.
            # Create self-loop edges for virtual tokens (needed by decoder layers)
            num_query_tokens = batch_size * self.num_virtual_tokens
            self_loop_index = torch.arange(num_query_tokens, device=device).unsqueeze(0).repeat(2, 1)
            self_loop_attr = torch.zeros((num_query_tokens, self.edge_dim), device=device)

            # The decoder expects a global feature `y` as well. We can use the processed `sog_y`.
            fused_y = sog_y

            for layer in self.backbone.decoder_tf_layers:
                fused_query_tokens, _, fused_y = layer(
                    fused_query_tokens,
                    self_loop_index,
                    self_loop_attr,
                    fused_y,
                    query_batch,
                )
        else:
            # Skip decoder layers - use cross-attention output directly
            # fused_query_tokens are already ready for pooling
            pass

        # 5. Aggregate virtual tokens and predict
        # We perform global mean pooling over the virtual tokens for each graph.
        graph_representation = global_mean_pool(fused_query_tokens, query_batch)

        # Pass the final graph representation through the prediction head.
        prediction = self.prediction_head(graph_representation)

        # Squeeze if prediction_out_dim is 1
        return prediction.squeeze(-1)
