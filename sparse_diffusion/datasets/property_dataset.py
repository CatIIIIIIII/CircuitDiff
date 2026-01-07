"""
Dataset for graph property prediction task.
Extends SOGNLSTDataset to return labels (area, power, slack).

Normalization Options:
- normalization: 'standard', 'minmax', 'robust', or dict mapping property_name to scaler type
  * 'standard': Z-score normalization (mean=0, std=1)
  * 'minmax': Scale to [0,1] range
  * 'robust': Median and IQR based (outlier-resistant)
  * dict: {'area': 'robust', 'power': 'standard', 'slack': None}

- log_transform: List of property names to apply log transformation before normalization
  * Useful for properties with large scale differences (area, power)
  * Adds small epsilon (1e-8) to avoid log(0)

Example usage in config:
```yaml
dataset:
  normalization: 'robust'        # Same for all properties
  log_transform: ['area', 'power']  # Log transform area and power

# Or per-property control:
dataset:
  normalization:
    area: 'robust'
    power: 'standard'
    slack: null      # No normalization
  log_transform: ['area', 'power']
```
"""
import os
import os.path as osp
import json
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

from sparse_diffusion.datasets.sog_nlst_dataset import (
    SOGNLSTDataset,
    SOGNLSTDataModule,
    RemoveYTransform
)


class PropertyPredictionDataset(SOGNLSTDataset):
    """
    Dataset for property prediction task.
    Loads graphs and their corresponding labels (area, power, slack).
    """

    def __init__(
        self,
        split,
        root,
        feat_type="sog",
        max_num_nodes=None,
        property_names=None,
        transform=None,
        pre_transform=None,
        pre_filter=None,
        normalization=None,  # 'standard', 'minmax', 'robust', or dict mapping property_name to scaler
        log_transform=None,  # list of property names to apply log transformation
        keep_continuous_features=False,  # If True, keep all features (one-hot + continuous)
        fitted_scalers=None,  # Pre-fitted scalers from train set (for val/test)
        outlier_removal_ratio=None,  # Ratio of outliers to remove (e.g., 0.05 removes top/bottom 2.5% each)
    ):
        self.property_names = property_names or ["area", "power", "slack"]
        self.labels_dict = {}
        self.normalization = normalization
        self.log_transform = log_transform or []
        self.scalers = fitted_scalers if fitted_scalers is not None else {}  # Use pre-fitted scalers or create new
        self.outlier_removal_ratio = outlier_removal_ratio  # Ratio of outliers to remove
        
        # Load labels BEFORE calling super().__init__ so they're available during get()
        self._load_labels(root, split)
        
        super().__init__(
            split=split,
            root=root,
            feat_type=feat_type,
            max_num_nodes=max_num_nodes,
            transform=transform,
            pre_transform=pre_transform,
            pre_filter=pre_filter,
            keep_continuous_features=keep_continuous_features,
        )
    
    def _load_labels(self, root, split):
        """Load all property labels from JSON files, remove outliers, and apply normalization."""
        for prop_name in self.property_names:
            label_file = osp.join(root, "label", f"{prop_name}.json")
            if osp.exists(label_file):
                with open(label_file, "r") as f:
                    raw_labels = json.load(f)
                
                # Remove outliers: NaN, inf, and extreme values
                cleaned_labels = {}
                removed_count = 0
                values_list = []
                
                for design_name, value in raw_labels.items():
                    # Check for NaN or inf
                    if isinstance(value, (int, float)):
                        if np.isnan(value) or np.isinf(value):
                            removed_count += 1
                            continue
                        values_list.append(value)
                        cleaned_labels[design_name] = value
                    else:
                        # Non-numeric value
                        removed_count += 1
                        continue
                
                if removed_count > 0:
                    print(f"Removed {removed_count} invalid {prop_name} labels (NaN/inf/non-numeric)")
                
                # Remove extreme outliers using percentile method (if outlier_removal_ratio is specified)
                if self.outlier_removal_ratio is not None and len(values_list) > 10:
                    values_array = np.array(values_list)
                    # Remove top and bottom outlier_removal_ratio/2 each
                    lower_percentile = (self.outlier_removal_ratio / 2) * 100
                    upper_percentile = (1 - self.outlier_removal_ratio / 2) * 100
                    lower_bound = np.percentile(values_array, lower_percentile)
                    upper_bound = np.percentile(values_array, upper_percentile)
                    
                    extreme_outliers = 0
                    final_labels = {}
                    for design_name, value in cleaned_labels.items():
                        if lower_bound <= value <= upper_bound:
                            final_labels[design_name] = value
                        else:
                            extreme_outliers += 1
                    
                    if extreme_outliers > 0:
                        print(f"Removed {extreme_outliers} extreme outliers from {prop_name} "
                              f"(removed {self.outlier_removal_ratio*100:.1f}%: outside [{lower_bound:.4f}, {upper_bound:.4f}])")
                    
                    self.labels_dict[prop_name] = final_labels
                else:
                    self.labels_dict[prop_name] = cleaned_labels
                
                print(f"Loaded {len(self.labels_dict[prop_name])} valid {prop_name} labels")
            else:
                print(f"Warning: Label file {label_file} not found")
                self.labels_dict[prop_name] = {}
    
        # Apply normalization if specified
        if self.normalization or self.log_transform:
            self._apply_normalization(split)

    def _apply_normalization(self, split):
        """Apply normalization and log transformation to labels."""
        for prop_name in self.property_names:
            if prop_name not in self.labels_dict:
                continue

            labels = self.labels_dict[prop_name]

            # Convert to numpy array for processing
            design_names = list(labels.keys())
            values = np.array([labels[name] for name in design_names])

            # Apply log transformation if specified
            if prop_name in self.log_transform:
                # Add small epsilon to avoid log(0)
                values = np.log(values + 1e-8)
                print(f"Applied log transformation to {prop_name} ({split} set)")

            # Apply normalization
            if self.normalization:
                # For train: create and fit a new scaler
                if split == "train":
                    scaler = self._get_scaler(prop_name)
                    if scaler is not None:
                        values_reshaped = values.reshape(-1, 1)
                        scaler.fit(values_reshaped)
                        self.scalers[prop_name] = scaler
                        print(f"Fitted {scaler.__class__.__name__} for {prop_name} on train set")
                        # Transform train values
                        values = scaler.transform(values_reshaped).flatten()
                # For val/test: use pre-fitted scaler from train
                else:
                    if prop_name in self.scalers:
                        scaler = self.scalers[prop_name]
                        values_reshaped = values.reshape(-1, 1)
                        values = scaler.transform(values_reshaped).flatten()
                        print(f"Transformed {prop_name} using train scaler ({split} set)")
                    else:
                        print(f"Warning: No fitted scaler found for {prop_name} in {split} set")

            # Update labels
            for i, design_name in enumerate(design_names):
                labels[design_name] = float(values[i])

    def _get_scaler(self, prop_name):
        """Get the appropriate scaler for a property."""
        if isinstance(self.normalization, dict):
            # Custom normalization per property
            scaler_type = self.normalization.get(prop_name, None)
        else:
            # Same normalization for all properties
            scaler_type = self.normalization

        if scaler_type == 'standard' or scaler_type is True:
            return StandardScaler()
        elif scaler_type == 'minmax':
            return MinMaxScaler()
        elif scaler_type == 'robust':
            return RobustScaler()
        else:
            return None

    def inverse_transform_labels(self, labels):
        """
        Inverse transform normalized labels back to original scale.

        Args:
            labels: torch.Tensor of shape (batch_size,) or (batch_size, num_properties)

        Returns:
            torch.Tensor: Inverse transformed labels (same shape as input)
        """
        labels_np = labels.cpu().numpy()
        
        # Handle 1D case (single property)
        if labels_np.ndim == 1:
            labels_np = labels_np.reshape(-1, 1)
            was_1d = True
        else:
            was_1d = False
        
        transformed = np.copy(labels_np)

        for i, prop_name in enumerate(self.property_names):
            # First apply inverse normalization if scaler exists
            if prop_name in self.scalers:
                scaler = self.scalers[prop_name]
                prop_values = labels_np[:, i].reshape(-1, 1)
                transformed[:, i] = scaler.inverse_transform(prop_values).flatten()

            # Then apply inverse log transformation if needed
            # Note: log transform is applied BEFORE normalization, so inverse log comes AFTER inverse normalization
            if prop_name in self.log_transform:
                # Original: log(x + 1e-8), so inverse: exp(x) - 1e-8
                transformed[:, i] = np.exp(transformed[:, i]) - 1e-8

        # Reshape back to original shape
        if was_1d:
            transformed = transformed.flatten()

        return torch.from_numpy(transformed).to(labels.device)

    def get_scaler_stats(self, prop_name):
        """Get statistics of the fitted scaler for a property."""
        if prop_name not in self.scalers:
            return None

        scaler = self.scalers[prop_name]
        if hasattr(scaler, 'mean_'):
            return {'mean': scaler.mean_[0], 'scale': scaler.scale_[0]}
        elif hasattr(scaler, 'min_'):
            return {'min': scaler.min_[0], 'scale': scaler.scale_[0]}
        elif hasattr(scaler, 'center_'):
            return {'center': scaler.center_[0], 'scale': scaler.scale_[0]}
        else:
            return None

    def get(self, idx):
        """Override get to add labels."""
        data = super().get(idx)
        
        # Extract design name from data.name
        design_name = data.name
        
        # Get labels for this design
        labels = []
        for prop_name in self.property_names:
            if design_name in self.labels_dict.get(prop_name, {}):
                label_value = self.labels_dict[prop_name][design_name]
                labels.append(label_value)
            else:
                # If label not found, use NaN (will be filtered out)
                labels.append(float('nan'))
        
        # Add labels to data
        data.labels = torch.tensor(labels, dtype=torch.float)
        
        return data


class PropertyPredictionDataModule(SOGNLSTDataModule):
    """
    DataModule for property prediction task.
    """
    
    def __init__(self, cfg):
        self.cfg = cfg
        self.datadir = cfg.dataset.datadir
        
        import pathlib
        from hydra.utils import get_original_cwd
        base_path = pathlib.Path(get_original_cwd())
        root_path = os.path.join(base_path, self.datadir)
        
        feat_type = getattr(cfg.dataset, "feat_type", "sog")
        max_num_nodes = getattr(cfg.dataset, "max_num_nodes", None)
        property_names = getattr(
            cfg.dataset, "property_names", ["area", "power", "slack"]
        )
        normalization = getattr(cfg.dataset, "normalization", None)
        log_transform = getattr(cfg.dataset, "log_transform", [])
        keep_continuous_features = getattr(
            cfg.dataset, "keep_continuous_features", False
        )
        
        transform = RemoveYTransform()
        
        # Always use property data for splitting (default behavior)
        custom_split_ratio = getattr(cfg.dataset, "custom_split_ratio", 0.9)  # Default 9:1 split
        custom_split_seed = getattr(cfg.dataset, "custom_split_seed", getattr(cfg.train, 'seed', 42) if hasattr(cfg, 'train') else 42)
        outlier_removal_ratio = getattr(cfg.dataset, "outlier_removal_ratio", None)  # Ratio of outliers to remove
        
        # Always use property data for splitting
        if True:  # Always use custom split based on property data
            # Use property data for splitting: load all data and split manually
            print("\n" + "="*60)
            print("Using PROPERTY DATA SPLIT")
            print(f"Split ratio: {custom_split_ratio} train/test (seed={custom_split_seed})")
            if outlier_removal_ratio is not None:
                print(f"Outlier removal ratio: {outlier_removal_ratio*100:.1f}%")
            print("="*60)
            
            # Load all data with a temporary dataset to get labels (after outlier removal)
            print("Loading all property labels...")
            temp_dataset = PropertyPredictionDataset(
                split="train",  # Use train split to load all available data
                root=root_path,
                feat_type=feat_type,
                max_num_nodes=max_num_nodes,
                property_names=property_names,
                transform=transform,
                normalization=None,  # Don't normalize yet
                log_transform=[],  # Don't log transform yet
                keep_continuous_features=keep_continuous_features,
                fitted_scalers=None,
                outlier_removal_ratio=outlier_removal_ratio,  # Pass outlier removal ratio
            )
            
            # Get all design names that have valid labels for ALL properties
            valid_design_names = set()
            for prop_name in property_names:
                if prop_name in temp_dataset.labels_dict:
                    if len(valid_design_names) == 0:
                        valid_design_names = set(temp_dataset.labels_dict[prop_name].keys())
                    else:
                        # Intersection: only keep designs that have labels for ALL properties
                        valid_design_names = valid_design_names.intersection(
                            set(temp_dataset.labels_dict[prop_name].keys())
                        )
            
            valid_design_names = sorted(list(valid_design_names))
            print(f"Found {len(valid_design_names)} designs with valid labels for all properties")
            
            # Split into train/test using custom ratio
            np.random.seed(custom_split_seed)
            n_total = len(valid_design_names)
            n_train = int(n_total * custom_split_ratio)
            indices = np.arange(n_total)
            np.random.shuffle(indices)
            train_indices = indices[:n_train]
            test_indices = indices[n_train:]
            
            train_design_names = [valid_design_names[i] for i in train_indices]
            test_design_names = [valid_design_names[i] for i in test_indices]
            
            print(f"Custom split: {len(train_design_names)} train, {len(test_design_names)} test")
            
            # Create filtered label dictionaries for train and test
            train_labels_dict = {}
            test_labels_dict = {}
            for prop_name in property_names:
                train_labels_dict[prop_name] = {
                    name: temp_dataset.labels_dict[prop_name][name]
                    for name in train_design_names
                    if name in temp_dataset.labels_dict.get(prop_name, {})
                }
                test_labels_dict[prop_name] = {
                    name: temp_dataset.labels_dict[prop_name][name]
                    for name in test_design_names
                    if name in temp_dataset.labels_dict.get(prop_name, {})
                }
            
            # Create train dataset with filtered labels
            print("\nCreating train dataset with property data split...")
            train_dataset = PropertyPredictionDataset(
                split="train",
                root=root_path,
                feat_type=feat_type,
                max_num_nodes=max_num_nodes,
                property_names=property_names,
                transform=transform,
                normalization=normalization,
                log_transform=log_transform,
                keep_continuous_features=keep_continuous_features,
                fitted_scalers=None,
                outlier_removal_ratio=None,  # Already removed outliers in temp_dataset
            )
            # Override labels_dict with filtered labels
            train_dataset.labels_dict = train_labels_dict
            # Apply normalization
            if normalization or log_transform:
                train_dataset._apply_normalization("train")
            
            # Get fitted scalers from train dataset
            fitted_scalers = train_dataset.scalers
            print(f"Train dataset fitted scalers: {list(fitted_scalers.keys())}")
            
            # Create test dataset with filtered labels
            print("Creating test dataset with property data split...")
            test_dataset = PropertyPredictionDataset(
                split="test",
                root=root_path,
                feat_type=feat_type,
                max_num_nodes=max_num_nodes,
                property_names=property_names,
                transform=transform,
                normalization=normalization,
                log_transform=log_transform,
                keep_continuous_features=keep_continuous_features,
                fitted_scalers=fitted_scalers,
                outlier_removal_ratio=None,  # Already removed outliers in temp_dataset
            )
            # Override labels_dict with filtered labels
            test_dataset.labels_dict = test_labels_dict
            # Apply normalization
            if normalization or log_transform:
                test_dataset._apply_normalization("test")
            
            # Use test as val for compatibility
            val_dataset = test_dataset
            
            datasets = {
                "train": train_dataset,
                "val": val_dataset,
                "test": test_dataset,
            }
        
        # Filter out samples with NaN labels
        for split_name, dataset in datasets.items():
            valid_indices = []
            for i in range(len(dataset)):
                data = dataset[i]
                if not torch.isnan(data.labels).any():
                    valid_indices.append(i)
            
            if len(valid_indices) < len(dataset):
                print(f"Filtered {split_name}: {len(valid_indices)}/{len(dataset)} samples with valid labels")
                valid_data_list = [dataset[i] for i in valid_indices]
                datasets[split_name].data, datasets[split_name].slices = (
                    datasets[split_name].collate(valid_data_list)
                )
        
        # Apply subset sampling if configured
        random_subset = getattr(cfg.dataset, "random_subset", None)
        if random_subset is not None and random_subset > 0:
            import random
            
            original_train_size = len(datasets["train"])
            original_val_size = len(datasets["val"])
            original_test_size = len(datasets["test"])
            
            if random_subset < 1.0:
                train_subset_size = max(1, int(original_train_size * random_subset))
                val_subset_size = max(1, int(original_val_size * random_subset))
                test_subset_size = max(1, int(original_test_size * random_subset))
            else:
                train_subset_size = min(int(random_subset), original_train_size)
                val_subset_size = min(int(random_subset), original_val_size)
                test_subset_size = min(int(random_subset), original_test_size)
            
            random.seed(42)
            np.random.seed(42)
            
            train_indices = np.random.choice(
                original_train_size, train_subset_size, replace=False
            )
            val_indices = np.random.choice(
                original_val_size, val_subset_size, replace=False
            )
            test_indices = np.random.choice(
                original_test_size, test_subset_size, replace=False
            )
            
            train_data_list = [datasets["train"][i] for i in train_indices]
            val_data_list = [datasets["val"][i] for i in val_indices]
            test_data_list = [datasets["test"][i] for i in test_indices]
            
            datasets["train"].data, datasets["train"].slices = (
                datasets["train"].collate(train_data_list)
            )
            datasets["val"].data, datasets["val"].slices = (
                datasets["val"].collate(val_data_list)
            )
            datasets["test"].data, datasets["test"].slices = (
                datasets["test"].collate(test_data_list)
            )
            
            print(
                f"Using subset: {train_subset_size}/"
                f"{original_train_size} train samples, "
                f"{val_subset_size}/{original_val_size} val samples, "
                f"{test_subset_size}/{original_test_size} test samples"
            )
        
        self.train_dataset = datasets["train"]
        self.val_dataset = datasets["val"]
        self.test_dataset = datasets["test"]
        
        # Call AbstractDataModule.__init__
        from sparse_diffusion.datasets.abstract_dataset import AbstractDataModule
        AbstractDataModule.__init__(self, cfg, datasets)

