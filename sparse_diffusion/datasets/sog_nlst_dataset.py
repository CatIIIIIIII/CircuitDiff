import os
import os.path as osp
import pathlib
import json
import random

import torch
import numpy as np
import dgl
from tqdm import tqdm
from torch_geometric.data import InMemoryDataset, Data
from hydra.utils import get_original_cwd

from sparse_diffusion.utils import PlaceHolder
from sparse_diffusion.datasets.abstract_dataset import (
    MolecularDataModule,
    AbstractDatasetInfos,
)
from sparse_diffusion.datasets.dataset_utils import (
    load_pickle,
    save_pickle,
    Statistics,
)
import sparse_diffusion.utils as utils


class RemoveYTransform:
    def __call__(self, data):
        data.y = torch.zeros((1, 0), dtype=torch.float)
        return data


class SOGNLSTDataset(InMemoryDataset):

    def __init__(
        self,
        split,
        root,
        feat_type="nlst",  # 'nlst' or 'sog'
        max_num_nodes=None,  # Filter out graphs with more nodes than this
        transform=None,
        pre_transform=None,
        pre_filter=None,
        keep_continuous_features=False,  # If True, keep all features (one-hot + continuous)
    ):
        self.split = split
        self.feat_type = feat_type
        self.max_num_nodes = max_num_nodes
        self.keep_continuous_features = keep_continuous_features

        super().__init__(root, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

        self.statistics = Statistics(
            num_nodes=load_pickle(self.processed_paths[1]),
            node_types=torch.from_numpy(np.load(self.processed_paths[2])).float(),
            bond_types=torch.from_numpy(np.load(self.processed_paths[3])).float(),
        )

    @property
    def raw_file_names(self):
        return ["meta_train.json", "meta_test.json", "meta_test.json"]

    @property
    def processed_file_names(self):
        # Add max_num_nodes suffix if specified
        suffix = f"_max{self.max_num_nodes}" if self.max_num_nodes is not None else ""
        # Add continuous features suffix if specified
        if self.keep_continuous_features:
            suffix += "_continuous"
        
        if self.split == "train":
            return [
                f"train_{self.feat_type}{suffix}.pt",
                f"train_{self.feat_type}{suffix}_n.pickle",
                f"train_{self.feat_type}{suffix}_node_types.npy",
                f"train_{self.feat_type}{suffix}_bond_types.npy",
            ]
        elif self.split == "val":
            return [
                f"val_{self.feat_type}{suffix}.pt",
                f"val_{self.feat_type}{suffix}_n.pickle",
                f"val_{self.feat_type}{suffix}_node_types.npy",
                f"val_{self.feat_type}{suffix}_bond_types.npy",
            ]
        else:
            return [
                f"test_{self.feat_type}{suffix}.pt",
                f"test_{self.feat_type}{suffix}_n.pickle",
                f"test_{self.feat_type}{suffix}_node_types.npy",
                f"test_{self.feat_type}{suffix}_bond_types.npy",
            ]

    def download(self):
        # Data should already be present in data_filtered/
        print(f"Using existing data from {self.root}")
        pass

    def process(self):
        # Load meta data
        if self.split == "train":
            meta_file = osp.join(self.root, "meta_train.json")
        else:  # val and test both use meta_test.json
            meta_file = osp.join(self.root, "meta_test.json")

        with open(meta_file, "r") as f:
            meta_data = json.load(f)

        # Load labels
        labels = {}
        for label_type in ["area", "power", "slack"]:
            label_file = osp.join(self.root, "label", f"{label_type}.json")
            with open(label_file, "r") as f:
                labels[label_type] = json.load(f)

        # No need to split - train uses meta_train.json, val and test use meta_test.json

        # Process each design
        data_list = []
        feat_dir = osp.join(self.root, f"{self.feat_type}_feat")

        for design in tqdm(meta_data, desc=f"Processing {self.split} data"):
            design_name = design["name"]
            design_dir = osp.join(feat_dir, design_name)

            # Skip if design directory doesn't exist
            if not osp.exists(design_dir):
                print(f"Warning: {design_dir} not found, skipping")
                continue

            # Extract the simple name from the full path
            simple_name = design_name.split("/")[-1] if "/" in design_name else design_name

            # Load node features
            node_file = osp.join(design_dir, f"{simple_name}_node.npy")
            if not osp.exists(node_file):
                print(f"Warning: {node_file} not found, skipping")
                continue
            node_feats_raw = np.load(node_file)
            
            # Determine what features to use based on keep_continuous_features flag
            if self.keep_continuous_features:
                # Keep all features (one-hot + continuous)
                node_feats = node_feats_raw
                # For continuous features, use the raw features as float tensor
                x = torch.from_numpy(node_feats).float()
            else:
                # Extract only one-hot encoding part (discard continuous features)
                if self.feat_type == "sog":
                    node_feats = node_feats_raw[:, :11]  # Only keep 11-dim one-hot
                else:  # nlst
                    node_feats = node_feats_raw[:, :24]  # Only keep 24-dim one-hot
                
                # Convert node one-hot to discrete indices (like QM9)
                x = torch.from_numpy(np.argmax(node_feats, axis=1)).long()

            # Load edge index from DGL graph
            dgl_file = osp.join(design_dir, f"{simple_name}.bin")
            if not osp.exists(dgl_file):
                print(f"Warning: {dgl_file} not found, skipping")
                continue
            
            # Load DGL graph and extract edge_index
            graphs, _ = dgl.load_graphs(dgl_file)
            dgl_graph = graphs[0]
            
            # Extract edge_index from DGL graph (convert to PyG format)
            src, dst = dgl_graph.edges()
            edge_index = torch.stack([src, dst], dim=0)
            
            # Filter by max_num_nodes if specified
            if self.max_num_nodes is not None and x.shape[0] > self.max_num_nodes:
                continue  # Skip this graph

            # For edges: all existing edges are type 1 (like QM9, where 0=no edge, 1-4=edge types)
            # Type 0 (no edge) is implicit - not stored in edge_index
            edge_attr = torch.ones(edge_index.shape[1], dtype=torch.long)

            # Convert to undirected graph (add reverse edges)
            # Hardware graphs are typically directed, but the model expects undirected graphs
            edge_index, edge_attr = utils.to_undirected(edge_index, edge_attr)

            # Get label if available
            y = torch.zeros((1, 0), dtype=torch.float)

            data = Data(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                y=y,
                name=design_name,
            )

            if self.pre_filter is not None and not self.pre_filter(data):
                continue
            if self.pre_transform is not None:
                data = self.pre_transform(data)

            if data.edge_index.numel() > 0:
                data_list.append(data)

        print(f"Processed {len(data_list)} designs for {self.split} split")

        # Compute statistics manually for continuous features
        statistics = self._compute_statistics(data_list)

        save_pickle(statistics.num_nodes, self.processed_paths[1])
        np.save(self.processed_paths[2], statistics.node_types)
        np.save(self.processed_paths[3], statistics.bond_types)
        torch.save(self.collate(data_list), self.processed_paths[0])

    def _compute_statistics(self, data_list):
        """Compute statistics for discrete node and edge types (like QM9)"""
        num_nodes = {}
        
        # Determine number of classes based on feat_type
        if self.feat_type == "sog":
            num_node_classes = 11
        else:  # nlst
            num_node_classes = 24
        
        # Edge types: 2 classes (0=no edge, 1=edge exists) - same as QM9 philosophy
        num_edge_classes = 2
        
        node_types = np.zeros(num_node_classes)
        bond_types = np.zeros(num_edge_classes)

        for data in data_list:
            n = data.x.shape[0]
            if n in num_nodes:
                num_nodes[n] += 1
            else:
                num_nodes[n] = 1

            # Count node types
            if self.keep_continuous_features:
                # For continuous features, extract one-hot part and count
                # Assuming first 11 (SOG) or 24 (NLST) dims are one-hot
                if data.x.dim() == 2:  # (num_nodes, num_features)
                    # Extract one-hot part
                    onehot_part = data.x[:, :num_node_classes]
                    # Get the argmax to find the node type
                    for node_feat in onehot_part:
                        node_type_idx = torch.argmax(node_feat).item()
                        node_types[node_type_idx] += 1
                else:
                    # Fallback: uniform distribution
                    node_types += 1
            else:
                # For discrete node types, count directly
                for node_type in data.x:
                    node_types[node_type.item()] += 1

            # Count edges (like QM9's edge_counts function)
            total_pairs = data.num_nodes * (data.num_nodes - 1)
            num_edges = data.edge_attr.shape[0]
            num_non_edges = total_pairs - num_edges

            # Type 0: no edge, Type 1: edge exists
            bond_types[0] += num_non_edges
            bond_types[1] += num_edges

        # Add eps for classes that don't exist to avoid division by zero / probability 0
        eps = 1.0
        node_types = node_types + eps
        bond_types = bond_types + eps
        
        # Normalize
        node_types = node_types / node_types.sum()
        bond_types = bond_types / bond_types.sum()

        return Statistics(
            num_nodes=num_nodes,
            node_types=node_types,
            bond_types=bond_types,
        )


class SOGNLSTDataModule(MolecularDataModule):
    def __init__(self, cfg):
        self.cfg = cfg
        self.datadir = cfg.dataset.datadir
        base_path = pathlib.Path(get_original_cwd())
        root_path = os.path.join(base_path, self.datadir)

        feat_type = getattr(cfg.dataset, "feat_type", "nlst")
        max_num_nodes = getattr(cfg.dataset, "max_num_nodes", None)
        keep_continuous_features = getattr(cfg.dataset, "keep_continuous_features", False)

        transform = RemoveYTransform()

        datasets = {
            "train": SOGNLSTDataset(
                split="train",
                root=root_path,
                feat_type=feat_type,
                max_num_nodes=max_num_nodes,
                transform=RemoveYTransform(),
                keep_continuous_features=keep_continuous_features,
            ),
            "val": SOGNLSTDataset(
                split="val",
                root=root_path,
                feat_type=feat_type,
                max_num_nodes=max_num_nodes,
                transform=RemoveYTransform(),
                keep_continuous_features=keep_continuous_features,
            ),
            "test": SOGNLSTDataset(
                split="test",
                root=root_path,
                feat_type=feat_type,
                max_num_nodes=max_num_nodes,
                transform=transform,
                keep_continuous_features=keep_continuous_features,
            ),
        }

        # Apply subset sampling if configured
        random_subset = getattr(cfg.dataset, "random_subset", None)
        if random_subset is not None and random_subset > 0:
            # Save original sizes for printing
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

        self.statistics = {
            "train": datasets["train"].statistics,
            "val": datasets["val"].statistics,
            "test": datasets["test"].statistics,
        }
        super().__init__(cfg, datasets)


class SOGNLSTInfos(AbstractDatasetInfos):
    def __init__(self, datamodule, cfg):
        # basic settings
        self.name = "sog_nlst"
        self.is_molecular = False  # Hardware graphs, not molecular

        # statistics
        self.statistics = datamodule.statistics

        # Determine number of node classes based on feat_type (discrete types like QM9)
        feat_type = getattr(cfg.dataset, "feat_type", "nlst")
        if feat_type == "sog":
            num_node_types = 11
        else:  # nlst
            num_node_types = 24

        # Edge types: 2 classes (0=no edge, 1=edge exists) - same for both SOG and NLST
        num_edge_types = 2

        # Create encoder/decoder for node types (like QM9's atom_encoder)
        self.atom_encoder = {i: i for i in range(num_node_types)}
        self.atom_decoder = [i for i in range(num_node_types)]

        super().complete_infos(datamodule.statistics, self.atom_encoder)

        # dimensions settings (discrete types)
        self.output_dims = PlaceHolder(X=num_node_types, E=num_edge_types, y=0)

        # Force correct num_node_types (in case complete_infos changed it)
        self.num_node_types = num_node_types
        self.num_edge_types = num_edge_types

        # No special weights for hardware graphs
        self.atom_weights = None
        self.max_weight = None
