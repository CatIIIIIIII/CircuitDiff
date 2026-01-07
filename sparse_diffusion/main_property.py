"""
Training script for graph property prediction.
Predicts hardware design properties: area, power, slack, at (arrival time), etc.
Supports any property defined in dataset.property_names.
"""
import hydra
from omegaconf import DictConfig
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
import torch
import torch.nn as nn

from sparse_diffusion.models.graph_property_predictor import GraphPropertyPredictor
from sparse_diffusion.datasets.property_dataset import PropertyPredictionDataModule
from sparse_diffusion.utils import PlaceHolder


class PropertyPredictionModule(pl.LightningModule):
    """PyTorch Lightning module for property prediction."""

    def __init__(self, cfg, input_dims):
        super().__init__()
        self.cfg = cfg
        self.save_hyperparameters(ignore=['input_dims'])
        self._eps = 1e-8

        # Check if we're using dual branch mode
        self.use_dual_branch = cfg.model.get('use_dual_branch', False)
        self.num_continuous_features = cfg.model.get('num_continuous_features', 2)
        
        # Model
        self.model = GraphPropertyPredictor(
            n_layers=cfg.model.n_layers,
            input_dims=input_dims,
            hidden_dims=cfg.model.hidden_dims,
            num_properties=len(cfg.dataset.property_names),
            dropout=cfg.model.get('dropout', 0.1),
            pooling=cfg.model.get('pooling', 'mean'),
            use_dual_branch=self.use_dual_branch,
            num_continuous_features=self.num_continuous_features,
            continuous_hidden_dim=cfg.model.get('continuous_hidden_dim', 64),
            fusion_method=cfg.model.get('fusion_method', 'concat'),
        )

        # Load pre-trained SOG encoder weights if checkpoint provided
        if cfg.model.get('pretrained_sog_checkpoint'):
            self._load_pretrained_sog_encoder(
                self.model, 
                cfg.model.pretrained_sog_checkpoint
            )

        # Freeze encoder if specified
        if cfg.model.get('freeze_encoder', False):
            print("Freezing encoder parameters (input layers and transformers)...")
            self._freeze_encoder(self.model)

        # Loss function
        self.criterion = nn.MSELoss()
        self.mae_criterion = nn.L1Loss()

        # For logging
        self.property_names = cfg.dataset.property_names
        
        # Store whether we're using continuous features
        self.keep_continuous_features = getattr(
            cfg.dataset, "keep_continuous_features", False
        )
        
        # Print dual branch configuration
        if self.use_dual_branch:
            print(f"\n{'='*60}")
            print("Dual-Branch Architecture Enabled")
            print(f"{'='*60}")
            print(f"  Discrete features: {input_dims.X - self.num_continuous_features} dims")
            print(f"  Continuous features: {self.num_continuous_features} dims")
            print(f"  Fusion method: {cfg.model.get('fusion_method', 'concat')}")
            print(f"{'='*60}\n")

    def _load_pretrained_sog_encoder(self, model, checkpoint_path):
        """
        Load pre-trained SOG encoder weights.
        Maps SOG encoder weights to GraphPropertyPredictor layers.
        
        Args:
            model: GraphPropertyPredictor instance to load weights into
            checkpoint_path: Path to checkpoint file (relative or absolute)
        """
        import os
        
        # Resolve path (handle relative paths)
        if not os.path.isabs(checkpoint_path):
            # Try relative to current working directory
            if os.path.exists(checkpoint_path):
                resolved_path = checkpoint_path
            else:
                # Try relative to project root (assuming we're in sparse_diffusion/)
                project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                resolved_path = os.path.join(project_root, checkpoint_path)
        else:
            resolved_path = checkpoint_path
        
        # Check if file exists
        if not os.path.exists(resolved_path):
            raise FileNotFoundError(
                f"Pre-trained checkpoint not found: {checkpoint_path}\n"
                f"Resolved path: {resolved_path}"
            )
        
        print(f"\n{'='*60}")
        print(f"Loading pre-trained SOG encoder from:")
        print(f"  Original path: {checkpoint_path}")
        print(f"  Resolved path: {resolved_path}")
        print(f"{'='*60}")
        
        try:
            checkpoint = torch.load(resolved_path, map_location='cpu')
        except Exception as e:
            raise RuntimeError(
                f"Failed to load checkpoint from {resolved_path}:\n{str(e)}"
            )
        
        # Extract state dict
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
        
        # Mapping from SOG encoder layers to GraphPropertyPredictor layers
        # SOG encoder structure:
        #   - sog_lin_in_X -> lin_in_X (only for discrete branch in dual-branch mode)
        #   - sog_lin_in_E -> lin_in_E  
        #   - sog_lin_in_y -> lin_in_y (SKIP: dimension mismatch)
        #   - sog_tf_layers -> tf_layers
        #
        # Note: In dual-branch mode, sog_lin_in_X expects 11-dim input (discrete features only)
        #       The continuous branch is newly initialized and not loaded from checkpoint
        
        # Note: We skip sog_lin_in_y because:
        # - Pre-trained: y is 50-dim timestep encoding
        # - Property prediction: y is 1-dim placeholder
        # This layer is not critical for transfer learning
        weight_mapping = {
            'sog_lin_in_X': 'lin_in_X',
            'sog_lin_in_E': 'lin_in_E',
            # 'sog_lin_in_y': 'lin_in_y',  # Skip: dimension mismatch
            'sog_tf_layers': 'tf_layers',
        }
        
        # Build mapped state dict
        mapped_state_dict = {}
        for key, value in state_dict.items():
            # Remove 'model.' prefix if present
            clean_key = key.replace('model.', '') if key.startswith('model.') else key
            
            # Check if this is a SOG encoder parameter
            matched = False
            for sog_name, target_name in weight_mapping.items():
                if clean_key.startswith(sog_name):
                    # Replace SOG prefix with target prefix
                    new_key = clean_key.replace(sog_name, target_name)
                    mapped_state_dict[new_key] = value
                    matched = True
                    break
            
            if matched:
                continue
        
        if not mapped_state_dict:
            print("⚠️  Warning: No matching SOG encoder parameters found!")
            return
        
        print(f"Found {len(mapped_state_dict)} SOG encoder parameters to load")
        
        # Load the mapped weights
        missing_keys, unexpected_keys = model.load_state_dict(
            mapped_state_dict, strict=False
        )
        
        # Filter out expected missing keys (regression head, pooling layers)
        expected_missing = [
            'graph_pooling', 'regression_head', 'out_ln', 'lin_out'
        ]
        actual_missing = [
            k for k in missing_keys 
            if not any(exp in k for exp in expected_missing)
        ]
        
        if actual_missing:
            print(f"⚠️  Missing keys (encoder): {actual_missing[:5]}...")
        
        print("✅ Successfully loaded pre-trained SOG encoder weights!")
        print(f"   Loaded layers: {list(weight_mapping.values())}")
        print(f"   Skipped: lin_in_y (dimension mismatch: 50-dim vs 1-dim)")
        
        # Verify loading by checking if parameters changed
        loaded_count = len(mapped_state_dict)
        print(f"✅ Loaded {loaded_count} parameters from SOG encoder")
    
    def _freeze_encoder(self, model):
        """Freeze encoder layers (input projection and transformers)."""
        frozen_params = 0
        total_params = 0
        
        # Note: We freeze lin_in_X, lin_in_E, and tf_layers
        # lin_in_y is NOT frozen (it wasn't loaded from pre-trained model)
        freeze_patterns = ['lin_in_X', 'lin_in_E', 'tf_layers']
        
        for name, param in model.named_parameters():
            total_params += 1
            if any(pattern in name for pattern in freeze_patterns):
                param.requires_grad = False
                frozen_params += 1
        
        print(f"   Frozen {frozen_params}/{total_params} parameters")
        print(f"   Trainable: lin_in_y, regression head, and pooling layers")

    def forward(self, batch):
        import torch.nn.functional as F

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
                X_condition = F.one_hot(batch.x.long(), num_classes=self.model.lin_in_X.in_features).float()
        
        # Edge features are always discrete (edge type)
        edge_attr_one_hot = F.one_hot(batch.edge_attr.long(), num_classes=self.model.lin_in_E.in_features).float()
        y = torch.zeros(batch.batch.max().item() + 1, self.model.lin_in_y.in_features, device=batch.x.device)
        
        return self.model(
            X=X_condition,
            edge_attr=edge_attr_one_hot,
            edge_index=batch.edge_index,
            y=y,
            batch=batch.batch,
            continuous_features=continuous_features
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

        # MAPE: Mean Absolute Percentage Error (ignoring very small values)
        # Only compute MAPE for samples where |target| > threshold to avoid division issues
        mape_threshold = 0.05  # Ignore targets < 0.05 (5%)
        valid_mask = abs_target > mape_threshold
        if valid_mask.sum() > 0:
            mape = (diff[valid_mask].abs() / abs_target[valid_mask]).mean() * 100.0
        else:
            # Fallback if all values are too small
            mape = torch.tensor(0.0, device=pred.device)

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
        
        # Get batch size from graph batch
        batch_size = batch.batch.max().item() + 1
        
        # Store predictions and labels for epoch-end evaluation
        if not hasattr(self, 'train_predictions'):
            self.train_predictions = []
            self.train_labels = []
        
        self.train_predictions.append(predictions.detach())
        self.train_labels.append(batch.labels.detach())
        
        self.log('train/loss', loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        
        return loss
    
    def on_train_epoch_end(self):
        """Compute and log evaluation metrics on training set at epoch end."""
        if not hasattr(self, 'train_predictions') or len(self.train_predictions) == 0:
            return
        
        # Concatenate all predictions and labels
        all_predictions = torch.cat(self.train_predictions, dim=0)
        all_labels = torch.cat(self.train_labels, dim=0)
        
        # Compute metrics for each property
        for i, prop_name in enumerate(self.property_names):
            if len(self.property_names) == 1:
                prop_pred = all_predictions
                prop_label = all_labels if all_labels.dim() == 1 else all_labels[:, i]
            else:
                prop_pred = all_predictions[:, i]
                prop_label = all_labels[:, i]
            
            # Compute evaluation metrics
            metrics = self._compute_scale_invariant_metrics(prop_pred, prop_label)
            for metric_name, metric_value in metrics.items():
                self.log(
                    f'train/{prop_name}_{metric_name}',
                    metric_value,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=(metric_name in ['pcc', 'r2']),
                )
        
        # Clear stored predictions and labels
        self.train_predictions = []
        self.train_labels = []
    
    def validation_step(self, batch, batch_idx):
        predictions = self(batch).squeeze(-1)  # (batch_size, num_properties) -> squeeze if 1 property
        loss = self.criterion(predictions, batch.labels)
        mae = self.mae_criterion(predictions, batch.labels)
        
        # Get batch size from graph batch
        batch_size = batch.batch.max().item() + 1

        multi_property = len(self.property_names) > 1
        aggregated_metrics = {} if multi_property else None

        # Log per-property metrics
        for i, prop_name in enumerate(self.property_names):
            if len(self.property_names) == 1:
                prop_pred = predictions
                prop_label = batch.labels if batch.labels.dim() == 1 else batch.labels[:, i]
            else:
                prop_pred = predictions[:, i]
                prop_label = batch.labels[:, i]
            
            # Compute evaluation metrics
            extra_metrics = self._compute_scale_invariant_metrics(prop_pred, prop_label)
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
                    prog_bar=(metric_name in ['r2', 'nmae']),
                    batch_size=batch_size,
                )

        self.log('val/loss', loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch_size)
        
        return loss
    
    def test_step(self, batch, batch_idx):
        predictions = self(batch).squeeze(-1)  # (batch_size, num_properties) -> squeeze if 1 property
        loss = self.criterion(predictions, batch.labels)
        mae = self.mae_criterion(predictions, batch.labels)
        
        # Get batch size from graph batch
        batch_size = batch.batch.max().item() + 1

        multi_property = len(self.property_names) > 1
        aggregated_metrics = {} if multi_property else None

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
            self.log(f'test/{prop_name}_mse', prop_loss, on_step=False, on_epoch=True, batch_size=batch_size)
            self.log(f'test/{prop_name}_mae', prop_mae, on_step=False, on_epoch=True, batch_size=batch_size)

            extra_metrics = self._compute_scale_invariant_metrics(prop_pred, prop_label)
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
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.cfg.train.lr,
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
    print("Graph Property Prediction Training")
    print("="*60)
    
    pl.seed_everything(cfg.train.seed)
    
    # Create dataset
    print("\nLoading datasets...")
    datamodule = PropertyPredictionDataModule(cfg)
    
    # Compute input dimensions
    print("\nComputing input dimensions...")
    data = next(iter(datamodule.train_dataloader()))

    # Check if we're using continuous features or discrete node types
    keep_continuous_features = getattr(cfg.dataset, "keep_continuous_features", False)
    if keep_continuous_features:
        # For continuous features, input dimension is the feature vector size
        num_node_types = data.x.shape[1]  # Feature dimension
        print(f"Using continuous features with dimension: {num_node_types}")
    else:
        # For discrete node types (like QM9), use max index + 1
        num_node_types = data.x.max().item() + 1
        print(f"Using discrete node types: {num_node_types} classes")

    num_edge_types = data.edge_attr.max().item() + 1

    input_dims = PlaceHolder(
        X=num_node_types,
        E=num_edge_types,
        y=1,  # Simple placeholder
    )

    print(f"Input dimensions: X={input_dims.X}, E={input_dims.E}, y={input_dims.y}")
    
    # Create model
    print("\nCreating model...")
    model = PropertyPredictionModule(cfg, input_dims)
    
    # Count trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")
    
    if cfg.model.get('freeze_encoder', False):
        encoder_params = sum(
            p.numel() for name, p in model.named_parameters() 
            if any(x in name for x in ['lin_in_X', 'lin_in_E', 'lin_in_y', 'tf_layers'])
        )
        head_params = sum(
            p.numel() for name, p in model.named_parameters() 
            if p.requires_grad and 'regression_head' in name
        )
        print(f"  └─ Frozen encoder: {encoder_params:,} parameters")
        print(f"  └─ Trainable regression head: {head_params:,} parameters")
    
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
