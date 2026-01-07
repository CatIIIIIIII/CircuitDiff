"""
Training script for query-based fine-tuning on pre-trained conditional model.
Fine-tunes a pre-trained ConditionalGraphTransformerConv for property prediction
using learnable query tokens.
"""
import hydra
from omegaconf import DictConfig
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
import torch
import torch.nn as nn
import torch.nn.functional as F

from sparse_diffusion.models.query_property_predictor import SOGFineTuningModel
from sparse_diffusion.models.conditional_transformer_model import ConditionalGraphTransformerConv
from sparse_diffusion.datasets.property_dataset import PropertyPredictionDataModule
from sparse_diffusion.utils import PlaceHolder


class QueryFineTuningModule(pl.LightningModule):
    """PyTorch Lightning module for query-based fine-tuning."""

    def __init__(self, cfg, input_dims, condition_dims):
        super().__init__()
        self.cfg = cfg
        self.save_hyperparameters(ignore=['input_dims', 'condition_dims'])
        self._eps = 1e-8

        # Store whether we're using continuous features and dual-branch mode
        self.keep_continuous_features = getattr(cfg.dataset, "keep_continuous_features", False)
        self.use_dual_branch = getattr(cfg.model, "use_dual_branch", False)
        
        # Store continuous feature indices (assuming fanin and fanout are last 2 features)
        # For SOG: one-hot is 11-dim, continuous is 2-dim (fanin, fanout) at positions 11:13
        self.num_continuous_features = getattr(cfg.model, "num_continuous_features", 2)

        # Create backbone model (ConditionalGraphTransformerConv)
        backbone = self._create_backbone(input_dims, condition_dims)
        
        # Load pre-trained weights if checkpoint provided
        if cfg.model.backbone.get('checkpoint'):
            self._load_pretrained_backbone(backbone, cfg.model.backbone.checkpoint,
                                           cfg.model.backbone.get('state_dict_key'))

        # Load pre-trained SOG encoder and fusion transformer if checkpoint provided
        if cfg.model.get('pretrained_sog_checkpoint'):
            self._load_pretrained_sog_components(backbone, cfg.model.pretrained_sog_checkpoint)

        # Freeze backbone if specified (but not the new dual-branch components)
        if cfg.model.get('freeze_backbone', True):
            print("Freezing backbone parameters...")
            for param in backbone.parameters():
                param.requires_grad = False
        
        # Get architecture configuration
        use_nlst_encoder = getattr(cfg.model, "use_nlst_encoder", True)
        use_decoder_layers = getattr(cfg.model, "use_decoder_layers", False)  # Default to False
        
        print(f"\n{'='*60}")
        print(f"Architecture Configuration from Config:")
        print(f"  use_nlst_encoder: {use_nlst_encoder}")
        print(f"  use_decoder_layers: {use_decoder_layers}")
        print(f"{'='*60}\n")
        
        # Create fine-tuning model with learnable queries and optional dual-branch
        self.model = SOGFineTuningModel(
            backbone=backbone,
            num_virtual_tokens=cfg.model.num_virtual_tokens,
            hidden_dim=cfg.model.backbone.hidden_dims.dx,
            edge_dim=cfg.model.backbone.hidden_dims.de,
            prediction_out_dim=cfg.model.prediction_out_dim,
            dropout=cfg.model.dropout,
            use_dual_branch=self.use_dual_branch,
            num_continuous_features=self.num_continuous_features,
            continuous_hidden_dim=getattr(cfg.model, "continuous_hidden_dim", 64),
            fusion_method=getattr(cfg.model, "fusion_method", "concat"),
        )

        # Loss function
        self.criterion = nn.MSELoss()
        self.mae_criterion = nn.L1Loss()

        # For logging
        self.property_names = cfg.dataset.property_names

    def _create_backbone(self, input_dims, condition_dims):
        """Create the ConditionalGraphTransformerConv backbone."""
        cfg = self.cfg.model.backbone
        
        # Create output dims (same as input for autoencoder-like structure)
        output_dims = PlaceHolder(
            X=cfg.output_dims.X,
            E=cfg.output_dims.E,
            y=cfg.output_dims.y,
        )
        
        backbone = ConditionalGraphTransformerConv(
            n_layers=cfg.n_layers,
            input_dims=input_dims,
            condition_dims=condition_dims,
            hidden_dims=dict(cfg.hidden_dims),
            output_dims=output_dims,
            dropout=cfg.dropout,
            sn_hidden_dim=cfg.get('sn_hidden_dim', 0),
            output_y=cfg.get('output_y', False),
        )
        
        return backbone
    
    def _load_pretrained_backbone(self, backbone, checkpoint_path, state_dict_key=None):
        """Load pre-trained weights into the backbone."""
        print(f"Loading pre-trained backbone from: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # Extract state dict
        if state_dict_key:
            state_dict = checkpoint
            for key in state_dict_key.split('.'):
                state_dict = state_dict[key]
        else:
            # Try common keys
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            elif 'model' in checkpoint:
                state_dict = checkpoint['model']
            else:
                state_dict = checkpoint
        
        # Load weights
        missing_keys, unexpected_keys = backbone.load_state_dict(state_dict, strict=False)
        
        if missing_keys:
            print(f"Missing keys: {missing_keys}")
        if unexpected_keys:
            print(f"Unexpected keys: {unexpected_keys}")
        
        print("Successfully loaded pre-trained backbone!")

    def _load_pretrained_sog_components(self, backbone, checkpoint_path):
        """Load pre-trained SOG encoder and fusion transformer parameters."""
        print(f"Loading pre-trained SOG components from: {checkpoint_path}")
        
        # Handle legacy module paths by temporarily adding them to sys.modules
        import sys
        missing_modules = []
        
        # Map old module names to new ones
        module_mappings = {
            'datasets': 'sparse_diffusion.datasets',
            'diffusion': 'sparse_diffusion.diffusion',
            'models': 'sparse_diffusion.models',
            'metrics': 'sparse_diffusion.metrics',
        }
        
        for old_name, new_name in module_mappings.items():
            if old_name not in sys.modules:
                # Import the actual module and map it to the old name
                exec(f'import {new_name}')
                sys.modules[old_name] = sys.modules[new_name]
                missing_modules.append(old_name)
        
        try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        finally:
            # Clean up temporary modules
            for mod in missing_modules:
                if mod in sys.modules:
                    del sys.modules[mod]

        # Extract state dict - try common keys
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint

        # Get original parameter values for verification
        original_params = {}
        for name, param in backbone.named_parameters():
            if ('nlst' in name.lower() or 'sog' in name.lower() or 'cross_attn' in name.lower() or 
                'edge_cross_attn' in name.lower() or 'decoder_tf_layers' in name.lower()):
                original_params[name] = param.clone()

        # More comprehensive filtering for SOG-related parameters
        # Include: NLST encoder (if use_nlst_encoder=True), SOG encoder, cross-attention, decoder layers
        filtered_state_dict = {}
        for key, value in state_dict.items():
            key_lower = key.lower()
            # Strip 'model.' prefix if present (common in PyTorch Lightning checkpoints)
            clean_key = key.replace('model.', '') if key.startswith('model.') else key

            # Include NLST encoder components (if use_nlst_encoder is enabled)
            if ('nlst' in key_lower and ('lin_in' in key_lower or 'tf_layers' in key_lower)):
                filtered_state_dict[clean_key] = value
            # Include SOG encoder components
            elif ('sog' in key_lower and ('lin_in' in key_lower or 'tf_layers' in key_lower)):
                filtered_state_dict[clean_key] = value
            # Include cross-attention and fusion components
            elif ('cross_attn' in key_lower or 'edge_cross_attn' in key_lower):
                filtered_state_dict[clean_key] = value
            # Include decoder transformer layers
            elif 'decoder_tf_layers' in key_lower:
                filtered_state_dict[clean_key] = value
            # Include any parameter that contains 'sog' or 'nlst' - be more permissive
            elif 'sog' in key_lower or 'nlst' in key_lower:
                filtered_state_dict[clean_key] = value

        if not filtered_state_dict:
            print("Warning: No NLST/SOG-related parameters found in checkpoint!")
            # Print available keys for debugging
            print("Available keys in checkpoint:")
            for key in list(state_dict.keys())[:20]:  # Show first 20 keys
                print(f"  {key}")
            return

        print(f"Found {len(filtered_state_dict)} pre-trained parameters (NLST/SOG encoder, cross-attention, decoder):")
        for key in sorted(filtered_state_dict.keys()):
            print(f"  {key}")

        # Load the filtered parameters
        result = backbone.load_state_dict(filtered_state_dict, strict=False)

        if result.missing_keys:
            # Filter out expected missing keys (output layers, etc.)
            unexpected_missing = [k for k in result.missing_keys if not any(
                x in k.lower() for x in ['out_ln', 'lin_out', 'edge_fusion']
            )]
            if unexpected_missing:
                print(f"WARNING  Missing keys in backbone (not in checkpoint): {len(unexpected_missing)} keys")
        if result.unexpected_keys:
            print(f"WARNING  Unexpected keys in checkpoint: {len(result.unexpected_keys)} keys")

        print(f"Successfully loaded {len(filtered_state_dict)} parameters from pre-trained model!")
        
        # Determine loaded components
        components = []
        if any('nlst' in k.lower() for k in filtered_state_dict.keys()):
            components.append("NLST encoder")
        if any('sog' in k.lower() for k in filtered_state_dict.keys()):
            components.append("SOG encoder")
        if any('cross_attn' in k.lower() for k in filtered_state_dict.keys()):
            components.append("cross-attention")
        if any('decoder' in k.lower() for k in filtered_state_dict.keys()):
            components.append("decoder layers")
        
        print(f"Loaded components: {', '.join(components)}")

        # Save loaded weight names to a txt file
        import os
        checkpoint_basename = os.path.basename(checkpoint_path)
        checkpoint_basename = checkpoint_basename.replace('.ckpt', '')
        output_dir = "outputs/loaded_weights"
        os.makedirs(output_dir, exist_ok=True)
        weight_file = f"{checkpoint_basename}_sog_weights.txt"
        output_file = os.path.join(output_dir, weight_file)

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(f"Loaded SOG weights from: {checkpoint_path}\n")
            num_params = len(filtered_state_dict)
            f.write(f"Total number of loaded parameters: {num_params}\n")
            f.write("="*80 + "\n\n")
            f.write("Loaded parameter names:\n")
            f.write("-"*80 + "\n")
            for key in sorted(filtered_state_dict.keys()):
                f.write(f"{key}\n")

        print(f"Saved loaded weight names to: {output_file}")

        # Verify that the weights were actually loaded by checking if any parameters changed
        loaded_count = 0
        for name, param in backbone.named_parameters():
            if name in original_params:
                if not torch.equal(param, original_params[name]):
                    loaded_count += 1

        print(f"Verification: {loaded_count} parameters were actually updated from checkpoint")
        
        # Count loaded components
        nlst_encoder_count = sum(1 for k in filtered_state_dict.keys() if 'nlst_' in k.lower() or 'nlst' in k.lower() and 'tf_layers' in k.lower())
        sog_encoder_count = sum(1 for k in filtered_state_dict.keys() if 'sog_' in k.lower())
        cross_attn_count = sum(1 for k in filtered_state_dict.keys() if 'cross_attn' in k.lower())
        decoder_count = sum(1 for k in filtered_state_dict.keys() if 'decoder_tf_layers' in k.lower())
        
        if nlst_encoder_count > 0:
            print(f"   ├─ NLST encoder: {nlst_encoder_count} parameters")
        print(f"   ├─ SOG encoder: {sog_encoder_count} parameters")
        print(f"   ├─ Cross-attention: {cross_attn_count} parameters")
        print(f"   └─ Decoder layers: {decoder_count} parameters")
        
        # Analyze weight statistics to check if weights are trained
        self._analyze_weight_statistics(filtered_state_dict)
        
        if loaded_count == 0:
            print("WARNING  Warning: No parameters were updated - checkpoint loading may have failed!")
        elif loaded_count < len(filtered_state_dict):
            print(f"WARNING  Warning: Only {loaded_count}/{len(filtered_state_dict)} parameters were updated")
    
    def _analyze_weight_statistics(self, state_dict):
        """分析权重统计信息，检查是否训练过"""
        import numpy as np
        
        print("\n" + "="*60)
        print("权重质量检查")
        print("="*60)
        
        all_weights = []
        for name, param in state_dict.items():
            if 'weight' in name and 'norm' not in name.lower():
                weights = param.cpu().numpy().flatten()
                all_weights.extend(weights)
        
        if len(all_weights) == 0:
            print("WARNING  未找到权重参数进行分析")
            return
        
        all_weights = np.array(all_weights)
        
        mean = all_weights.mean()
        std = all_weights.std()
        weight_range = all_weights.max() - all_weights.min()
        sparsity = (np.abs(all_weights) < 0.001).sum() / len(all_weights)
        
        print(f"\n权重统计:")
        print(f"  均值: {mean:.6f}")
        print(f"  标准差: {std:.6f}")
        print(f"  范围: [{all_weights.min():.6f}, {all_weights.max():.6f}]")
        print(f"  稀疏性: {sparsity*100:.2f}% 的权重接近0")
        
        # 训练状态检查（改进的判断逻辑）
        checks = []
        
        # 检查1: 权重范围（最重要）
        # 训练后的权重应该有足够的动态范围
        if weight_range > 0.5:
            print(f"  + 权重范围充足（{weight_range:.3f}），说明权重有足够的动态范围")
            checks.append(True)
        elif weight_range > 0.1:
            print(f"  + 权重范围正常（{weight_range:.3f}）")
            checks.append(True)
        else:
            print(f"  WARNING  权重范围太小（{weight_range:.3f}），可能未训练")
            checks.append(False)
        
        # 检查2: 权重稀疏性
        # 训练后的权重不应该过度稀疏
        if sparsity < 0.1:
            print(f"  + 权重稀疏性很低（{sparsity*100:.2f}%），权重活跃")
            checks.append(True)
        elif sparsity < 0.5:
            print(f"  + 权重稀疏性正常（{sparsity*100:.2f}%）")
            checks.append(True)
        else:
            print(f"  WARNING  权重过度稀疏（{sparsity*100:.2f}%），可能未训练")
            checks.append(False)
        
        # 检查3: 权重分布特征
        # 训练后的权重：均值接近0是正常的（特别是用了LayerNorm），但标准差应该合理
        # 随机初始化：均值接近0，标准差通常在0.01-0.1（取决于初始化方法）
        # 训练后：标准差可能在0.01-0.1之间（如果用了归一化），也可能更大
        
        # 关键判断：如果标准差太小（<0.01），可能是未训练
        # 但如果标准差在合理范围（0.01-0.5），且范围足够大，很可能是训练过的
        if std < 0.01:
            print(f"  WARNING  标准差太小（{std:.6f}），可能未训练")
            checks.append(False)
        elif std > 0.5:
            print(f"  WARNING  标准差很大（{std:.6f}），可能训练不稳定")
            checks.append(False)
        else:
            # 标准差在合理范围内，结合其他指标判断
            if weight_range > 0.5 and sparsity < 0.1:
                print(f"  + 标准差合理（{std:.6f}），结合范围和稀疏性，权重很可能已训练")
                checks.append(True)
            else:
                print(f"  WARNING  标准差在合理范围（{std:.6f}），但需要结合其他指标判断")
                checks.append(True)  # 不扣分，因为可能是正常的
        
        # 检查4: 权重分布的非对称性（训练后的权重分布可能更非对称）
        # 计算偏度（skewness）的近似：如果分布明显非对称，可能是训练过的
        median = np.median(all_weights)
        if abs(mean - median) > 0.01:
            print(f"  + 权重分布非对称（均值={mean:.6f}, 中位数={median:.6f}），可能是训练后的特征")
            checks.append(True)
        else:
            # 对称分布也可能是训练过的，不扣分
            checks.append(True)
        
        passed = sum(checks)
        total = len(checks)
        print(f"\n评估: {passed}/{total} 项通过")
        
        # 综合判断
        if passed >= total * 0.75:
            if weight_range > 0.5 and sparsity < 0.1:
                print("OK 结论: 权重很可能已训练（范围充足，稀疏性低）")
            else:
                print("OK 结论: 权重很可能已训练")
        elif passed >= total * 0.5:
            print("WARNING  结论: 权重可能部分训练，建议检查训练日志")
        else:
            print("❌ 结论: 权重可能未训练，建议检查预训练过程")
        
        # 额外提示
        print(f"\n说明:")
        print(f"  - 均值接近0是正常的（特别是使用了LayerNorm的模型）")
        print(f"  - 标准差 {std:.6f} 在合理范围内（PyTorch默认初始化通常在0.01-0.1）")
        print(f"  - 权重范围 {weight_range:.3f} 和稀疏性 {sparsity*100:.2f}% 是关键指标")
        if weight_range > 0.5:
            print(f"  - OK 权重范围充足，说明权重有足够的表达能力")
        if sparsity < 0.1:
            print(f"  - OK 权重稀疏性很低，说明权重是活跃的")
        
        print("="*60)

    def forward(self, batch):
        """
        Forward pass for SOG-based property prediction.
        
        Args:
            batch: Contains SOG graph data with x, edge_index, edge_attr, batch
        """
        # ========== Dual-Branch Mode ==========
        if self.use_dual_branch:
            # Separate discrete and continuous features
            # Assume batch.x contains all features: [one-hot (11-dim) | continuous (2-dim)]
            # Total: 13 dimensions for SOG
            
            if batch.x.dim() == 2 and batch.x.shape[1] >= 11 + self.num_continuous_features:
                # Extract discrete one-hot features (first 11 dims)
                discrete_features = batch.x[:, :11]
                
                # Extract continuous features (last num_continuous_features dims)
                continuous_features = batch.x[:, 11:11+self.num_continuous_features].float()
                
                # Convert discrete features to one-hot if needed
                if discrete_features.dtype == torch.long or discrete_features.max() <= 10:
                    # If discrete indices, convert to one-hot
                    if discrete_features.dim() == 2 and discrete_features.shape[1] == 11:
                        # Already one-hot, just convert to float
                        X_condition = discrete_features.float()
                    else:
                        # Convert indices to one-hot
                        X_condition = F.one_hot(
                            discrete_features.squeeze(-1).long(), 
                            num_classes=11
                        ).float()
                else:
                    # Already one-hot encoded
                    X_condition = discrete_features.float()
            else:
                # Fallback: if data format doesn't match, use legacy behavior
                print(f"Warning: Expected dual-branch features but got shape {batch.x.shape}")
                X_condition = F.one_hot(
                    batch.x.long() if batch.x.dtype == torch.long else batch.x[:, 0].long(),
                    num_classes=11
                ).float()
                continuous_features = None
        
        # ========== Single-Branch Mode ==========
        else:
            continuous_features = None
            
            # Handle node features based on whether we're using continuous features
            if self.keep_continuous_features:
                # For continuous features, use them directly (already float)
                X_condition = batch.x.float()
            else:
                # Convert discrete features to one-hot float
                X_condition = F.one_hot(
                    batch.x.long(), 
                    num_classes=self.cfg.model.backbone.condition_dims.X
                ).float()
        
        # Edge features are always discrete (edge type)
        edge_attr_sog = F.one_hot(
            batch.edge_attr.long(),
            num_classes=self.cfg.model.backbone.condition_dims.E
        ).float()
        
        # Only pass X_continuous if dual-branch mode is enabled
        if self.use_dual_branch and continuous_features is not None:
            return self.model(
                X_condition=X_condition,
                edge_index_sog=batch.edge_index,
                edge_attr_sog=edge_attr_sog,
                batch_condition=batch.batch,
                X_continuous=continuous_features,
            )
        else:
            return self.model(
                X_condition=X_condition,
                edge_index_sog=batch.edge_index,
                edge_attr_sog=edge_attr_sog,
                batch_condition=batch.batch,
            )

    def _compute_scale_invariant_metrics(self, pred: torch.Tensor, target: torch.Tensor):
        """
        Compute key evaluation metrics for property prediction.
        
        Metrics:
        - PCC (Pearson Correlation Coefficient): Linear correlation
        - R² (Coefficient of Determination): Explained variance
        - MAPE (Mean Absolute Percentage Error): Relative prediction error
        """
        eps = self._eps
        pred = pred.view(-1)
        target = target.view(-1)

        diff = pred - target
        abs_target = target.abs()

        # MAPE: Mean Absolute Percentage Error
        mape = (diff.abs() / torch.clamp(abs_target, min=eps)).mean() * 100.0

        # R²: Coefficient of Determination
        target_mean = target.mean()
        pred_mean = pred.mean()
        ss_tot = torch.sum((target - target_mean) ** 2)
        ss_res = torch.sum(diff ** 2)
        r2 = 1.0 - ss_res / (ss_tot + eps)
        r2 = torch.where(ss_tot > eps, r2, torch.zeros_like(r2))

        # PCC: Pearson Correlation Coefficient
        target_std = torch.clamp(target.std(unbiased=False), min=eps)
        pred_std = torch.clamp(pred.std(unbiased=False), min=eps)
        cov = torch.mean((pred - pred_mean) * (target - target_mean))
        pcc = cov / (pred_std * target_std)

        return {
            'pcc': pcc,
            'r2': r2,
            'mape': mape,
        }
    
    def training_step(self, batch, batch_idx):
        predictions = self(batch).squeeze(-1)
        loss = self.criterion(predictions, batch.labels)
        mae = self.mae_criterion(predictions, batch.labels)
        
        batch_size = batch.batch.max().item() + 1
        
        # Log per-property metrics
        for i, prop_name in enumerate(self.property_names):
            if len(self.property_names) == 1:
                prop_pred = predictions
                prop_label = batch.labels if batch.labels.dim() == 1 else batch.labels[:, i]
            else:
                prop_pred = predictions[:, i]
                prop_label = batch.labels[:, i]
            
            prop_loss = self.criterion(prop_pred, prop_label)
            prop_mae = self.mae_criterion(prop_pred, prop_label)
            self.log(f'train/{prop_name}_mse', prop_loss, on_step=False, on_epoch=True, prog_bar=False, batch_size=batch_size)
            self.log(f'train/{prop_name}_mae', prop_mae, on_step=False, on_epoch=True, prog_bar=False, batch_size=batch_size)
        
        self.log('train/loss', loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        self.log('train/mae', mae, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        
        return loss
    
    def validation_step(self, batch, batch_idx):
        predictions = self(batch).squeeze(-1)
        # Loss computed in normalized/log space for training stability
        loss = self.criterion(predictions, batch.labels)
        
        batch_size = batch.batch.max().item() + 1

        # Get dataset for inverse transformation
        dataset = self.trainer.datamodule.val_dataset
        
        # Inverse transform to original scale for meaningful metrics
        try:
            pred_original = dataset.inverse_transform_labels(predictions)
            label_original = dataset.inverse_transform_labels(batch.labels)
        except Exception as e:
            # Fallback if inverse_transform fails (e.g., no normalization)
            print(f"Warning: inverse_transform failed: {e}, using normalized values")
            pred_original = predictions
            label_original = batch.labels
        
        mae = self.mae_criterion(pred_original, label_original)

        multi_property = len(self.property_names) > 1
        aggregated_metrics = {} if multi_property else None

        # Log per-property metrics
        for i, prop_name in enumerate(self.property_names):
            if len(self.property_names) == 1:
                prop_pred = predictions
                prop_label = batch.labels if batch.labels.dim() == 1 else batch.labels[:, i]
                prop_pred_orig = pred_original
                prop_label_orig = label_original
            else:
                prop_pred = predictions[:, i]
                prop_label = batch.labels[:, i]
                prop_pred_orig = pred_original[:, i]
                prop_label_orig = label_original[:, i]
            
            # Scale-invariant metrics computed on original scale
            extra_metrics = self._compute_scale_invariant_metrics(prop_pred_orig, prop_label_orig)
            for metric_name, metric_value in extra_metrics.items():
                metric_value = metric_value.detach()
                self.log(
                    f'val/{prop_name}_{metric_name}',
                    metric_value,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=(metric_name in ['pcc', 'r2']),
                    batch_size=batch_size,
                )
                if multi_property:
                    aggregated_metrics.setdefault(metric_name, []).append(metric_value)

        if multi_property:
            for metric_name, values in aggregated_metrics.items():
                stacked = torch.stack(values)
                self.log(
                    f'val/{metric_name}',
                    stacked.mean().detach(),
                    on_step=False,
                    on_epoch=True,
                    prog_bar=(metric_name in ['pcc', 'r2']),
                    batch_size=batch_size,
                )

        self.log('val/loss', loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        
        return loss
    
    def test_step(self, batch, batch_idx):
        predictions = self(batch).squeeze(-1)
        # Loss computed in normalized/log space
        loss = self.criterion(predictions, batch.labels)
        
        batch_size = batch.batch.max().item() + 1

        # Get dataset for inverse transformation
        dataset = self.trainer.datamodule.test_dataset
        
        # Inverse transform to original scale for meaningful metrics
        try:
            pred_original = dataset.inverse_transform_labels(predictions)
            label_original = dataset.inverse_transform_labels(batch.labels)
        except Exception as e:
            # Fallback if inverse_transform fails (e.g., no normalization)
            print(f"Warning: inverse_transform failed: {e}, using normalized values")
            pred_original = predictions
            label_original = batch.labels
        
        mae = self.mae_criterion(pred_original, label_original)

        multi_property = len(self.property_names) > 1
        aggregated_metrics = {} if multi_property else None

        # Log per-property metrics
        for i, prop_name in enumerate(self.property_names):
            if len(self.property_names) == 1:
                prop_pred = predictions
                prop_label = batch.labels if batch.labels.dim() == 1 else batch.labels[:, i]
                prop_pred_orig = pred_original
                prop_label_orig = label_original
            else:
                prop_pred = predictions[:, i]
                prop_label = batch.labels[:, i]
                prop_pred_orig = pred_original[:, i]
                prop_label_orig = label_original[:, i]
            
            # Loss in normalized space
            prop_loss = self.criterion(prop_pred, prop_label)
            # MAE in original space
            prop_mae = self.mae_criterion(prop_pred_orig, prop_label_orig)
            self.log(f'test/{prop_name}_mse', prop_loss, on_step=False, on_epoch=True, batch_size=batch_size)
            self.log(f'test/{prop_name}_mae', prop_mae, on_step=False, on_epoch=True, batch_size=batch_size)

            # Scale-invariant metrics computed on original scale
            extra_metrics = self._compute_scale_invariant_metrics(prop_pred_orig, prop_label_orig)
            for metric_name, metric_value in extra_metrics.items():
                metric_value = metric_value.detach()
                self.log(
                    f'test/{prop_name}_{metric_name}',
                    metric_value,
                    on_step=False,
                    on_epoch=True,
                    batch_size=batch_size,
                )
                if multi_property:
                    aggregated_metrics.setdefault(metric_name, []).append(metric_value)

        if multi_property:
            for metric_name, values in aggregated_metrics.items():
                stacked = torch.stack(values)
                self.log(
                    f'test/{metric_name}',
                    stacked.mean().detach(),
                    on_step=False,
                    on_epoch=True,
                    batch_size=batch_size,
                )

        self.log('test/loss', loss, on_step=False, on_epoch=True, batch_size=batch_size)
        self.log('test/mae', mae, on_step=False, on_epoch=True, batch_size=batch_size)
        
        return {'predictions': predictions, 'labels': batch.labels}
    
    def configure_optimizers(self):
        # Separate parameters into backbone and non-backbone groups
        backbone_params = []
        other_params = []
        
        # Get backbone learning rate (default to regular lr if not specified)
        backbone_lr = getattr(self.cfg.train, 'backbone_lr', self.cfg.train.lr)
        
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            
            # Check if parameter belongs to backbone
            if 'backbone' in name:
                backbone_params.append(param)
            else:
                other_params.append(param)
        
        # Create parameter groups with different learning rates
        param_groups = []
        if backbone_params:
            param_groups.append({
                'params': backbone_params,
                'lr': backbone_lr,
                'name': 'backbone'
            })
            print(f"\n[Optimizer] Backbone parameters: {len(backbone_params)} params, lr={backbone_lr}")
        
        if other_params:
            param_groups.append({
                'params': other_params,
                'lr': self.cfg.train.lr,
                'name': 'other'
            })
            print(f"[Optimizer] Other parameters: {len(other_params)} params, lr={self.cfg.train.lr}")
        
        optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=self.cfg.train.weight_decay,
        )
        
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=self.cfg.train.scheduler_patience,
            verbose=True,
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'monitor': 'val/loss',
                'interval': 'epoch',
                'frequency': 1,
            }
        }


@hydra.main(version_base="1.3", config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    print("="*60)
    print("Query-Based Fine-Tuning for Property Prediction")
    print("="*60)
    
    # Validate configuration
    if not cfg.model.get('type') == 'query_finetune':
        print("Warning: model.type should be 'query_finetune'")
    
    if not cfg.model.backbone.get('checkpoint'):
        print("Warning: No pre-trained checkpoint specified!")
        print("Set model.backbone.checkpoint in config to use pre-trained weights")
    
    pl.seed_everything(cfg.train.seed)
    
    # Create dataset
    print("\nLoading datasets...")
    datamodule = PropertyPredictionDataModule(cfg)
    
    # Create input dimensions for backbone
    print("\nSetting up model dimensions...")
    
    # Input dims (NLST - not used in this case, but required by backbone)
    input_dims = PlaceHolder(
        X=cfg.model.backbone.input_dims.X,
        E=cfg.model.backbone.input_dims.E,
        y=cfg.model.backbone.input_dims.y,
    )
    
    # Condition dims (SOG - this is what we're actually using)
    condition_dims = PlaceHolder(
        X=cfg.model.backbone.condition_dims.X,
        E=cfg.model.backbone.condition_dims.E,
        y=cfg.model.backbone.condition_dims.y,
    )
    
    print(f"Backbone input dims: X={input_dims.X}, E={input_dims.E}, y={input_dims.y}")
    print(f"Backbone condition dims (SOG): X={condition_dims.X}, E={condition_dims.E}, y={condition_dims.y}")
    
    # Check if using continuous features and dual-branch mode
    keep_continuous_features = getattr(cfg.dataset, "keep_continuous_features", False)
    use_dual_branch = getattr(cfg.model, "use_dual_branch", False)
    
    # Display feature mode
    if use_dual_branch:
        print("\n" + "=" * 60)
        print("🔀 DUAL-BRANCH MODE ENABLED")
        print("=" * 60)
        print(f"Branch A (Discrete): 11 classes (one-hot) → Uses PRE-TRAINED weights")
        print(f"Branch B (Continuous): {cfg.model.get('num_continuous_features', 2)} features → NEW trainable network")
        print(f"Fusion method: {cfg.model.get('fusion_method', 'concat').upper()}")
        print(f"Continuous hidden dim: {cfg.model.get('continuous_hidden_dim', 64)}")
        print(f"Data format: keep_continuous_features={keep_continuous_features} (must be True)")
        print("=" * 60 + "\n")
        
        # Validate configuration
        if not keep_continuous_features:
            print("WARNING  WARNING: Dual-branch mode requires keep_continuous_features=True!")
            print("WARNING  Please set dataset.keep_continuous_features=true in your config.")
    elif keep_continuous_features:
        print(f"Using continuous features: dimension={condition_dims.X}")
    else:
        print(f"Using discrete node types: {condition_dims.X} classes (one-hot encoding)")
    
    print(f"Number of virtual query tokens: {cfg.model.num_virtual_tokens}")
    print(f"Use NLST encoder on virtual tokens: {cfg.model.get('use_nlst_encoder', True)}")
    print(f"Use decoder layers after cross-attention: {cfg.model.get('use_decoder_layers', False)}")
    print(f"Freeze backbone: {cfg.model.get('freeze_backbone', True)}")
    print(f"Pre-trained backbone checkpoint: {cfg.model.backbone.get('checkpoint', 'None')}")
    print(f"Pre-trained SOG checkpoint: {cfg.model.get('pretrained_sog_checkpoint', 'None')}")
    
    # Create model
    print("\nCreating fine-tuning model...")
    model = QueryFineTuningModule(cfg, input_dims, condition_dims)
    
    # Count trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")
    
    # Show breakdown of trainable components in dual-branch mode
    if use_dual_branch:
        dual_branch_params = sum(p.numel() for name, p in model.named_parameters() 
                                if p.requires_grad and ('continuous_branch' in name or 'fusion_layer' in name))
        print(f"  └─ Dual-branch components: {dual_branch_params:,} parameters")
        query_params = sum(p.numel() for name, p in model.named_parameters() 
                          if p.requires_grad and 'virtual_tokens' in name)
        print(f"  └─ Virtual query tokens: {query_params:,} parameters")
        head_params = sum(p.numel() for name, p in model.named_parameters() 
                         if p.requires_grad and 'prediction_head' in name)
        print(f"  └─ Prediction head: {head_params:,} parameters")
    
    # Setup callbacks
    callbacks = [
        ModelCheckpoint(
            dirpath="checkpoints",
            filename="best-{epoch:02d}-{val_loss:.4f}",
            monitor="val/loss",
            mode="min",
            save_top_k=3,
        ),
        EarlyStopping(
            monitor="val/loss",
            patience=cfg.train.early_stopping_patience,
            mode="min",
        ),
    ]
    
    tensorboard_dir = cfg.general.get("tensorboard_dir", "tb_logs")
    tb_logger = TensorBoardLogger(
        save_dir=str(tensorboard_dir), 
        name="",  # Don't add name subdirectory
        version=cfg.general.name  # Use name as version (no version_x prefix)
    )
    
    # Override log_metrics to filter out 'epoch'
    original_log_metrics = tb_logger.log_metrics
    def filtered_log_metrics(metrics, step=None):
        filtered = {k: v for k, v in metrics.items() if k != 'epoch'}
        if filtered:
            original_log_metrics(filtered, step)
    tb_logger.log_metrics = filtered_log_metrics

    # Create trainer
    trainer = pl.Trainer(
        max_epochs=cfg.train.n_epochs,
        accelerator="gpu" if cfg.general.gpus > 0 else "cpu",
        devices=cfg.general.gpus if cfg.general.gpus > 0 else 1,
        logger=tb_logger,
        callbacks=callbacks,
        gradient_clip_val=cfg.train.get('gradient_clip_val', 1.0),
        log_every_n_steps=10,
    )
    
    # Train
    print("\nStarting training...")
    trainer.fit(model, datamodule=datamodule)

    run_test = cfg.general.get("run_test_after_train", False)
    if run_test:
        print("\nTesting...")
        trainer.test(model, datamodule=datamodule, ckpt_path="best")
    
    print("\nTraining complete!")
    print("="*60)


if __name__ == "__main__":
    main()

