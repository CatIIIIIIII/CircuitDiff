"""
Conditional Graph Transformer for conditional diffusion models.
Uses separate encoders for NLST and SOG, then cross-attention fusion.
"""
import torch
import torch.nn as nn
from torch import Tensor
from torch.nn import functional as F
from torch.nn.modules.normalization import LayerNorm

from torch_geometric.utils import sort_edge_index
from torch_geometric.nn.dense.linear import Linear as PyGLinear

from sparse_diffusion import utils
from sparse_diffusion.models.conv_transformer_model import XEyTransformerLayer
from sparse_diffusion.utils import filter_edge_index_to_valid_nodes


class CrossAttentionLayer(nn.Module):
    """
    Cross-attention layer that fuses SOG features into NLST features.
    Uses NLST as query, SOG as key and value.
    """

    def __init__(
        self,
        dx: int,  # Node feature dim (same for NLST and SOG)
        de: int,  # Edge feature dimension
        dy: int,  # Global feature dimension
        n_head: int,
        dropout: float = 0.1,
        layer_norm_eps: float = 1e-5,
    ):
        super().__init__()
        self.dx = dx
        self.n_head = n_head
        self.df = dx // n_head

        # Cross-attention: NLST (query) attends to SOG (key, value)
        self.lin_query = PyGLinear(dx, dx, bias=False)  # For NLST
        self.lin_key = PyGLinear(dx, dx, bias=False)    # For SOG
        self.lin_value = PyGLinear(dx, dx, bias=False)  # For SOG

        self.lin_out = PyGLinear(dx, dx)
        self.lin_skip = PyGLinear(dx, dx)

        self.norm = LayerNorm(dx, eps=layer_norm_eps)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        nlst_x: Tensor,  # NLST node features (N, dx)
        sog_x: Tensor,   # SOG node features (M, dx)
        nlst_batch: Tensor,  # NLST batch assignment (N,)
        sog_batch: Tensor,  # SOG batch assignment (M,) - REQUIRED
    ):
        """
        Cross-attention: NLST queries attend to SOG keys/values.

        Args:
            nlst_x: NLST node features (N, dx)
            sog_x: SOG node features (M, dx)
            nlst_batch: Batch assignment for NLST nodes (N,)
            sog_batch: Batch assignment for SOG nodes (M,) - REQUIRED

        Returns:
            Fused NLST features (N, dx)
        """
        H, C = self.n_head, self.df

        # sog_batch is required, no fallback
        assert sog_batch is not None, "sog_batch must be provided"
        effective_sog_batch = sog_batch

        # Project to query, key, value
        query = self.lin_query(nlst_x).view(-1, H, C)  # (N, H, C)
        key = self.lin_key(sog_x).view(-1, H, C)        # (M, H, C)
        value = self.lin_value(sog_x).view(-1, H, C)    # (M, H, C)

        # Compute attention scores: Q @ K^T / sqrt(d)
        # NLST queries attend to SOG keys
        attn_scores = torch.einsum(
            'nhc,mhc->nhm', query, key
        ) / (C ** 0.5)  # (N, H, M)

        # Mask attention to only attend within same graph
        # query i (from nlst, batch[i]) can only attend to keys j
        # (from sog, batch[j]) where nlst_batch[i] == effective_sog_batch[j]
        batch_mask = (
            nlst_batch.unsqueeze(1) == effective_sog_batch.unsqueeze(0)
        )  # (N, M)
        attn_scores = attn_scores.masked_fill(
            ~batch_mask.unsqueeze(1), float('-inf')
        )

        # Apply softmax
        attn_weights = F.softmax(attn_scores, dim=-1)  # (N, H, M)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        out = torch.einsum(
            'nhm,mhc->nhc', attn_weights, value
        )  # (N, H, C)
        out = out.contiguous().view(-1, H * C)  # (N, dx)

        # Output projection and residual
        out = self.lin_out(out)
        out = self.lin_skip(nlst_x) + out
        out = self.norm(out)

        return out


class ConditionalGraphTransformerConv(nn.Module):
    """
    Conditional Graph Transformer that processes both NLST and SOG.

    Architecture:
    1. NLST Encoder: Input projection (node, edge, global)
       + N transformer layers
    2. SOG Encoder: Input projection (node, edge, global)
       + N transformer layers
       (separate weights, same structure as NLST encoder)
    3. Cross Attention: Fuse SOG features into NLST features
    4. Decoder: Output projection layers
    """

    def __init__(
        self,
        n_layers: int,
        input_dims: utils.PlaceHolder,  # Main input dimensions (NLST)
        condition_dims: utils.PlaceHolder,  # Condition dimensions (SOG)
        hidden_dims: dict,
        output_dims: utils.PlaceHolder,
        dropout: float = 0.1,
        sn_hidden_dim: int = 0,
        output_y: bool = False,
    ):
        super().__init__()
        self.n_layers = n_layers
        self.out_dim_X = output_dims.X
        self.out_dim_E = output_dims.E
        self.out_dim_y = output_dims.y
        self.output_y = output_y
        self.dropout = dropout

        # ========== NLST Encoder ==========
        # Input projection for NLST (node, edge, global features)
        # Same structure as SOG encoder
        self.nlst_lin_in_X = nn.Linear(
            input_dims.X + sn_hidden_dim, hidden_dims["dx"]
        )
        self.nlst_lin_in_E = nn.Linear(
            input_dims.E, hidden_dims["de"]
        )
        self.nlst_lin_in_y = nn.Linear(
            input_dims.y, hidden_dims["dy"]
        )

        # NLST transformer layers
        self.nlst_tf_layers = nn.ModuleList([
            XEyTransformerLayer(
                dx=hidden_dims["dx"],
                de=hidden_dims["de"],
                dy=hidden_dims["dy"],
                n_head=hidden_dims["n_head"],
                dim_ffX=hidden_dims["dim_ffX"],
                dim_ffE=hidden_dims["dim_ffE"],
                dim_ffy=hidden_dims.get("dim_ffy", 128),
                dropout=dropout,
                last_layer=False,  # Don't update y in encoder
            )
            for i in range(n_layers)
        ])

        # ========== SOG Encoder ==========
        # Input projection for SOG (node, edge, global features)
        # Same structure as NLST encoder
        self.sog_lin_in_X = nn.Linear(
            condition_dims.X, hidden_dims["dx"]
        )
        # SOG edges use condition_dims.E
        # (2 edge types: 0=no edge, 1=edge exists)
        self.sog_lin_in_E = nn.Linear(
            condition_dims.E, hidden_dims["de"]
        )
        # SOG y uses same dimensionality as NLST y
        self.sog_lin_in_y = nn.Linear(
            input_dims.y, hidden_dims["dy"]
        )

        # SOG transformer layers (separate weights, same structure)
        self.sog_tf_layers = nn.ModuleList([
            XEyTransformerLayer(
                dx=hidden_dims["dx"],
                de=hidden_dims["de"],
                dy=hidden_dims["dy"],
                n_head=hidden_dims["n_head"],
                dim_ffX=hidden_dims["dim_ffX"],
                dim_ffE=hidden_dims["dim_ffE"],
                dim_ffy=hidden_dims.get("dim_ffy", 128),
                dropout=dropout,
                last_layer=False,  # Don't update y in encoder
            )
            for i in range(n_layers)
        ])

        # ========== Cross Attention ==========
        # Cross-attention to fuse SOG into NLST (for node features)
        self.cross_attn = CrossAttentionLayer(
            dx=hidden_dims["dx"],
            de=hidden_dims["de"],
            dy=hidden_dims["dy"],
            n_head=hidden_dims["n_head"],
            dropout=dropout,
        )

        # Cross-attention for edge features (aggregated to node level)
        # Reuse CrossAttentionLayer but with edge feature dimension
        # Note: We aggregate edge features to nodes first, so dimension
        # matches node feature dimension structure
        self.edge_cross_attn = CrossAttentionLayer(
            dx=hidden_dims["de"],  # Edge feature dim when aggregated to nodes
            de=hidden_dims["de"],
            dy=hidden_dims["dy"],
            n_head=hidden_dims["n_head"],
            dropout=dropout,
        )

        # Edge fusion: combine source and target node edge features
        self.edge_fusion = nn.Sequential(
            nn.Linear(hidden_dims["de"] * 2, hidden_dims["de"]),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims["de"], hidden_dims["de"]),
        )

        # ========== Decoder ==========
        # Decoder transformer layers (process fused features)
        self.decoder_tf_layers = nn.ModuleList([
            XEyTransformerLayer(
                dx=hidden_dims["dx"],
                de=hidden_dims["de"],
                dy=hidden_dims["dy"],
                n_head=hidden_dims["n_head"],
                dim_ffX=hidden_dims["dim_ffX"],
                dim_ffE=hidden_dims["dim_ffE"],
                dim_ffy=hidden_dims.get("dim_ffy", 128),
                dropout=dropout,
                last_layer=(
                    True if output_y else (i < n_layers - 1)
                ),
            )
            for i in range(n_layers)
        ])

        # Output projection
        self.out_ln_X = nn.LayerNorm(hidden_dims["dx"])
        self.out_ln_E = nn.LayerNorm(hidden_dims["de"])
        self.lin_out_X = nn.Linear(
            hidden_dims["dx"], output_dims.X
        )
        self.lin_out_E = nn.Linear(
            hidden_dims["de"], output_dims.E
        )

        if self.output_y:
            self.out_ln_y = nn.LayerNorm(hidden_dims["dy"])
            self.lin_out_y = nn.Linear(
                hidden_dims["dy"], output_dims.y
            )

    def forward(
        self,
        X,  # NLST node features (N, dx)
        X_condition,  # SOG node features (M, dx_cond)
        edge_attr,  # NLST edge attributes (M, de)
        edge_index,  # NLST edge indices (2, M)
        y,  # Global features (bs, dy)
        batch,  # NLST batch assignment (N,)
        batch_condition,  # SOG batch assignment (M,) - REQUIRED
        edge_index_sog,  # SOG edge indices (2, M_sog) - REQUIRED
        edge_attr_sog,  # SOG edge attributes (M_sog, de) - REQUIRED
    ):
        """
        Forward pass for conditional transformer.

        Args:
            X: NLST node features (N, input_dims.X)
            X_condition: SOG node features (M, condition_dims.X)
            edge_attr: NLST edge attributes (M, input_dims.E)
            edge_index: NLST edge indices (2, M)
            y: Global features (bs, input_dims.y)
            batch: NLST batch assignment (N,)
            batch_condition: SOG batch assignment (M,) - REQUIRED
            edge_index_sog: SOG edge indices (2, M_sog) - REQUIRED
            edge_attr_sog: SOG edge attributes (M_sog, de) - REQUIRED

        Returns:
            SparsePlaceHolder with processed features
        """
        # Validate required parameters
        assert batch_condition is not None, "batch_condition is required"
        assert edge_index_sog is not None, "edge_index_sog is required"
        assert edge_attr_sog is not None, "edge_attr_sog is required"

        # Filter edge_index_sog to only include valid node indices
        # This handles cases where SOG graph has more nodes than node features
        num_sog_nodes = X_condition.shape[0]
        edge_index_sog, edge_attr_sog = filter_edge_index_to_valid_nodes(
            edge_index_sog, edge_attr_sog, num_sog_nodes
        )

        # Save for residual connection
        X0 = X.clone()
        edge_attr0 = edge_attr.clone()
        y0 = y.clone()

        # ========== NLST Encoder ==========
        # Input projection for NLST (node, edge, global features)
        nlst_X = self.nlst_lin_in_X(X)
        nlst_edge_attr = self.nlst_lin_in_E(edge_attr)
        nlst_y = self.nlst_lin_in_y(y)

        # Process NLST through transformer layers
        for layer in self.nlst_tf_layers:
            nlst_X, nlst_edge_attr, nlst_y = layer(
                nlst_X, edge_index, nlst_edge_attr, nlst_y, batch
            )

        # ========== SOG Encoder ==========
        # Input projection for SOG (node, edge, global features)
        # Same structure as NLST encoder
        sog_X = self.sog_lin_in_X(X_condition)
        sog_edge_attr = self.sog_lin_in_E(edge_attr_sog)
        sog_y = self.sog_lin_in_y(y)

        # Process SOG through transformer layers
        # Use SOG's own edge structure and batch assignment
        for layer in self.sog_tf_layers:
            sog_X, sog_edge_attr, sog_y = layer(
                sog_X, edge_index_sog, sog_edge_attr, sog_y, batch_condition
            )

        # ========== Cross Attention ==========
        # Fuse SOG features into NLST features (node-level)
        # SOG and NLST may have different batch structures
        fused_X = self.cross_attn(nlst_X, sog_X, batch, batch_condition)

        # ========== Edge Fusion ==========
        # Fuse SOG edge features into NLST edge features
        # Strategy: Aggregate edge features to nodes, then fuse through
        # node-level cross-attention, finally reconstruct edge features

        # Aggregate NLST edge features to nodes (mean pooling)
        nlst_node_edge_feat = torch.zeros(
            nlst_X.shape[0], nlst_edge_attr.shape[1],
            device=nlst_X.device, dtype=nlst_X.dtype
        )
        nlst_node_edge_feat.index_add_(
            0, edge_index[0], nlst_edge_attr
        )
        # Normalize by out-degree
        nlst_out_degree = torch.zeros(
            nlst_X.shape[0], device=nlst_X.device, dtype=torch.long
        )
        nlst_out_degree.index_add_(
            0, edge_index[0],
            torch.ones(edge_index.shape[1], device=edge_index.device,
                       dtype=torch.long)
        )
        nlst_out_degree = nlst_out_degree.clamp(min=1).float().unsqueeze(-1)
        nlst_node_edge_feat = nlst_node_edge_feat / nlst_out_degree

        # Aggregate SOG edge features to nodes (mean pooling)
        sog_node_edge_feat = torch.zeros(
            sog_X.shape[0], sog_edge_attr.shape[1],
            device=sog_X.device, dtype=sog_X.dtype
        )
        sog_node_edge_feat.index_add_(
            0, edge_index_sog[0], sog_edge_attr
        )
        # Normalize by out-degree
        sog_out_degree = torch.zeros(
            sog_X.shape[0], device=sog_X.device, dtype=torch.long
        )
        sog_out_degree.index_add_(
            0, edge_index_sog[0],
            torch.ones(edge_index_sog.shape[1],
                       device=edge_index_sog.device, dtype=torch.long)
        )
        sog_out_degree = sog_out_degree.clamp(min=1).float().unsqueeze(-1)
        sog_node_edge_feat = sog_node_edge_feat / sog_out_degree

        # Fuse SOG edge node features into NLST using edge cross-attention
        fused_node_edge_feat = self.edge_cross_attn(
            nlst_node_edge_feat, sog_node_edge_feat, batch, batch_condition
        )

        # Reconstruct edge features from fused node edge features
        # Edge features come from source and target nodes
        fused_edge_src_feat = fused_node_edge_feat[edge_index[0]]
        fused_edge_dst_feat = fused_node_edge_feat[edge_index[1]]
        # Combine source and target edge features
        combined_edge_feat = torch.cat(
            [fused_edge_src_feat, fused_edge_dst_feat], dim=-1
        )
        # Apply fusion layer and residual connection
        fused_edge_attr = (
            self.edge_fusion(combined_edge_feat) + nlst_edge_attr
        )

        # ========== Global Features Fusion ==========
        # Fuse global features (y) - simple averaging for now
        fused_y = (nlst_y + sog_y) / 2.0

        # ========== Decoder ==========
        # Process fused features through decoder layers
        for layer in self.decoder_tf_layers:
            fused_X, fused_edge_attr, fused_y = layer(
                fused_X, edge_index, fused_edge_attr, fused_y, batch
            )

        # ========== Output Block ==========
        X = self.lin_out_X(self.out_ln_X(fused_X))
        edge_attr = self.lin_out_E(self.out_ln_E(fused_edge_attr))
        if self.output_y:
            y = self.lin_out_y(self.out_ln_y(fused_y))

        # Make results symmetrical
        top_edge_index, top_edge_attr = sort_edge_index(
            edge_index, edge_attr
        )
        _, bot_edge_attr = sort_edge_index(
            edge_index[[1, 0]], edge_attr
        )

        X = X[:, : self.out_dim_X] + X0[:, : self.out_dim_X]
        edge_attr = (
            top_edge_attr + bot_edge_attr + edge_attr0[:, : self.out_dim_E]
        )

        if self.output_y:
            y = y + y0[:, : self.out_dim_y]

        return utils.SparsePlaceHolder(
            node=X,
            edge_attr=edge_attr,
            edge_index=top_edge_index,
            y=y,
            batch=batch,
        )
