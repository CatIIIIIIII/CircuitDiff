"""
Combined dataset that loads both SOG and NLST features simultaneously.
SOG is used as condition, NLST is the main input for conditional diffusion.
"""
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
    mol_to_torch_geometric,  # Import QM9-style function
)
import sparse_diffusion.utils as utils


class RemoveYTransform:
    def __call__(self, data):
        data.y = torch.zeros((1, 0), dtype=torch.float)
        return data


def sog_nlst_to_torch_geometric(nlst_graph, nlst_node_feats, sog_graph, sog_node_feats, design_name):
    """
    Convert SOG_NLST data to PyG format following QM9 approach.

    Args:
        nlst_graph: DGL graph for NLST (main input)
        nlst_node_feats: numpy array of NLST node features
        sog_graph: DGL graph for SOG (condition)
        sog_node_feats: numpy array of SOG node features
        design_name: string identifier for the design

    Returns:
        PyG Data object with NLST and SOG features
    """
    # Process NLST (main input) - following QM9 sparse approach
    if nlst_graph is not None:
        nlst_src, nlst_dst = nlst_graph.edges()
        nlst_edge_index = torch.stack([nlst_src, nlst_dst], dim=0)

        # All existing edges are type 1 (exists)
        nlst_edge_attr = torch.ones(nlst_edge_index.shape[1], dtype=torch.long)

        # Convert to undirected graph
        nlst_edge_index, nlst_edge_attr = utils.to_undirected(nlst_edge_index, nlst_edge_attr)
    else:
        nlst_edge_index = torch.zeros((2, 0), dtype=torch.long)
        nlst_edge_attr = torch.zeros(0, dtype=torch.long)

    # Process SOG (condition) - following QM9 sparse approach
    if sog_graph is not None:
        sog_src, sog_dst = sog_graph.edges()
        sog_edge_index = torch.stack([sog_src, sog_dst], dim=0)

        # All existing edges are type 1 (exists)
        sog_edge_attr = torch.ones(sog_edge_index.shape[1], dtype=torch.long)

        # Convert to undirected graph
        sog_edge_index, sog_edge_attr = utils.to_undirected(sog_edge_index, sog_edge_attr)
    else:
        sog_edge_index = torch.zeros((2, 0), dtype=torch.long)
        sog_edge_attr = torch.zeros(0, dtype=torch.long)

    # Convert node features to discrete indices (following QM9 approach)
    x_nlst = torch.from_numpy(np.argmax(nlst_node_feats, axis=1)).long()
    x_sog = torch.from_numpy(np.argmax(sog_node_feats, axis=1)).long()

    # Create PyG data object
    data = Data(
        x=x_nlst,  # Main input: NLST discrete node types
        x_sog=x_sog,  # Condition: SOG discrete node types
        edge_index=nlst_edge_index,  # Main edges (sparse)
        edge_attr=nlst_edge_attr,  # Main edge attributes
        edge_index_sog=sog_edge_index,  # Condition edges (sparse)
        edge_attr_sog=sog_edge_attr,  # Condition edge attributes
        y=torch.zeros((1, 0), dtype=torch.float),  # No target
        name=design_name,
        sog_num_nodes=sog_node_feats.shape[0],
        nlst_num_nodes=nlst_node_feats.shape[0],
    )

    return data


class SOGNLSTCombinedDataset(InMemoryDataset):
    """
    Dataset that loads both SOG and NLST features simultaneously.
    Each data sample contains:
    - x_sog: SOG node features (condition)
    - x_nlst: NLST node features (main input)
    - edge_index: shared edge structure
    - edge_attr: shared edge attributes
    """

    def __init__(
        self,
        split,
        root,
        max_num_nodes=None,  # Filter out graphs with more nodes than this
        transform=None,
        pre_transform=None,
        pre_filter=None,
    ):
        self.split = split
        self.max_num_nodes = max_num_nodes

        super().__init__(root, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(
            self.processed_paths[0], weights_only=False
        )

        self.statistics = Statistics(
            num_nodes=load_pickle(self.processed_paths[1]),
            node_types=torch.from_numpy(
                np.load(self.processed_paths[2])
            ).float(),
            bond_types=torch.from_numpy(
                np.load(self.processed_paths[3])
            ).float(),
        )

    def collate(self, data_list):
        """
        Custom collate function to ensure x_sog is preserved.
        InMemoryDataset.collate() returns (data, slices) tuple for saving.
        PyG's DataLoader will use Batch.from_data_list() which preserves
        custom attributes.
        """
        # Call parent collate which returns (data, slices) tuple
        data, slices = super().collate(data_list)

        # x_sog should already be preserved in the data object by PyG's collate
        # since it's a standard attribute. No need to modify here.
        # The DataLoader will use Batch.from_data_list() which preserves
        # all attributes.

        return data, slices

    @property
    def raw_file_names(self):
        return ["meta_train.json", "meta_test.json", "meta_test.json"]

    @property
    def processed_file_names(self):
        if self.max_num_nodes is not None:
            suffix = f"_max{self.max_num_nodes}"
        else:
            suffix = ""

        if self.split == "train":
            return [
                f"train_combined{suffix}.pt",
                f"train_combined{suffix}_n.pickle",
                f"train_combined{suffix}_node_types.npy",
                f"train_combined{suffix}_bond_types.npy",
            ]
        elif self.split == "val":
            return [
                f"val_combined{suffix}.pt",
                f"val_combined{suffix}_n.pickle",
                f"val_combined{suffix}_node_types.npy",
                f"val_combined{suffix}_bond_types.npy",
            ]
        else:
            return [
                f"test_combined{suffix}.pt",
                f"test_combined{suffix}_n.pickle",
                f"test_combined{suffix}_node_types.npy",
                f"test_combined{suffix}_bond_types.npy",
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

        # Process each design
        data_list = []
        sog_feat_dir = osp.join(self.root, "sog_feat")
        nlst_feat_dir = osp.join(self.root, "nlst_feat")

        for design in tqdm(meta_data, desc=f"Processing {self.split} data"):
            design_name = design["name"]
            sog_design_dir = osp.join(sog_feat_dir, design_name)
            nlst_design_dir = osp.join(nlst_feat_dir, design_name)

            # Skip if either directory doesn't exist
            if (not osp.exists(sog_design_dir) or
                    not osp.exists(nlst_design_dir)):
                print(
                    f"Warning: {design_name} missing SOG or NLST data, "
                    f"skipping"
                )
                continue

            # Extract the simple name from the full path
            simple_name = (
                design_name.split("/")[-1]
                if "/" in design_name
                else design_name
            )

            # Load SOG node features
            sog_node_file = osp.join(sog_design_dir, f"{simple_name}_node.npy")
            if not osp.exists(sog_node_file):
                print(f"Warning: {sog_node_file} not found, skipping")
                continue
            sog_node_feats_raw = np.load(sog_node_file)
            sog_node_feats = sog_node_feats_raw[:, :11]  # 11-dim one-hot

            # Load NLST node features
            nlst_node_file = osp.join(
                nlst_design_dir, f"{simple_name}_node.npy"
            )
            if not osp.exists(nlst_node_file):
                print(f"Warning: {nlst_node_file} not found, skipping")
                continue
            nlst_node_feats_raw = np.load(nlst_node_file)
            nlst_node_feats = nlst_node_feats_raw[:, :24]  # 24-dim one-hot

            # Filter by max_num_nodes if specified (use NLST as main input)
            nlst_num_nodes = nlst_node_feats.shape[0]
            if (
                self.max_num_nodes is not None
                and nlst_num_nodes > self.max_num_nodes
            ):
                continue  # Skip this graph

            # Load NLST DGL graph for edge structure (main input)
            nlst_dgl_file = osp.join(nlst_design_dir, f"{simple_name}.bin")
            if not osp.exists(nlst_dgl_file):
                print(f"Warning: {nlst_dgl_file} not found, skipping")
                continue

            # Load NLST DGL graph
            nlst_graphs, _ = dgl.load_graphs(nlst_dgl_file)
            nlst_dgl_graph = nlst_graphs[0]

            # Load SOG DGL graph for condition
            sog_dgl_file = osp.join(sog_design_dir, f"{simple_name}.bin")
            if not osp.exists(sog_dgl_file):
                print(f"Warning: {sog_dgl_file} not found, skipping")
                continue

            # Load SOG DGL graph
            sog_graphs, _ = dgl.load_graphs(sog_dgl_file)
            sog_dgl_graph = sog_graphs[0]

            # Use QM9-style conversion function
            data = sog_nlst_to_torch_geometric(
                nlst_dgl_graph, nlst_node_feats,
                sog_dgl_graph, sog_node_feats,
                design_name
            )

            if self.pre_filter is not None and not self.pre_filter(data):
                continue
            if self.pre_transform is not None:
                data = self.pre_transform(data)

            if data.edge_index.numel() > 0:
                data_list.append(data)

        print(f"Processed {len(data_list)} designs for {self.split} split")

        # Compute statistics manually
        statistics = self._compute_statistics(data_list)

        save_pickle(statistics.num_nodes, self.processed_paths[1])
        np.save(self.processed_paths[2], statistics.node_types)
        np.save(self.processed_paths[3], statistics.bond_types)
        torch.save(self.collate(data_list), self.processed_paths[0])

    def _compute_statistics(self, data_list):
        """Compute statistics for discrete node and edge types following QM9 approach."""
        num_nodes = {}

        # NLST node types: 24 classes
        num_nlst_node_classes = 24

        nlst_node_types = np.zeros(num_nlst_node_classes)
        bond_types = np.zeros(2)  # 0=no edge, 1=edge exists

        for data in data_list:
            n = data.x.shape[0]
            if n in num_nodes:
                num_nodes[n] += 1
            else:
                num_nodes[n] = 1

            # Count NLST node types (main input) - following QM9 approach
            x = torch.nn.functional.one_hot(data.x, num_classes=num_nlst_node_classes)
            nlst_node_types += x.sum(dim=0).cpu().numpy()

            # Count edges following QM9 approach
            total_pairs = data.num_nodes * (data.num_nodes - 1)
            num_edges = data.edge_attr.shape[0]
            num_non_edges = total_pairs - num_edges

            # For SOG_NLST: edge_attr values are 0 or 1, where 1 means edge exists
            # Count the actual edge types in existing edges
            edge_type_counts = torch.nn.functional.one_hot(data.edge_attr, num_classes=2).sum(dim=0).cpu().numpy()

            # Type 0: no edge, Type 1: edge exists
            bond_types[0] += num_non_edges
            bond_types[1] += edge_type_counts[1]  # Only count edges marked as type 1

        # Normalize following QM9 approach
        nlst_node_types = nlst_node_types / nlst_node_types.sum() if nlst_node_types.sum() > 0 else nlst_node_types
        bond_types = bond_types / bond_types.sum() if bond_types.sum() > 0 else bond_types

        # Use NLST statistics for main statistics (since x is NLST)
        return Statistics(
            num_nodes=num_nodes,
            node_types=nlst_node_types,
            bond_types=bond_types,
        )


class SOGNLSTCombinedDataModule(MolecularDataModule):
    def __init__(self, cfg):
        self.cfg = cfg
        self.datadir = cfg.dataset.datadir
        base_path = pathlib.Path(get_original_cwd())
        root_path = os.path.join(base_path, self.datadir)

        max_num_nodes = getattr(cfg.dataset, "max_num_nodes", None)

        transform = RemoveYTransform()

        datasets = {
            "train": SOGNLSTCombinedDataset(
                split="train",
                root=root_path,
                max_num_nodes=max_num_nodes,
                transform=RemoveYTransform(),
            ),
            "val": SOGNLSTCombinedDataset(
                split="val",
                root=root_path,
                max_num_nodes=max_num_nodes,
                transform=RemoveYTransform(),
            ),
            "test": SOGNLSTCombinedDataset(
                split="test",
                root=root_path,
                max_num_nodes=max_num_nodes,
                transform=transform,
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
                train_subset_size = max(
                    1, int(original_train_size * random_subset)
                )
                val_subset_size = max(
                    1, int(original_val_size * random_subset)
                )
                test_subset_size = max(
                    1, int(original_test_size * random_subset)
                )
            else:
                train_subset_size = min(
                    int(random_subset), original_train_size
                )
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


class SOGNLSTCombinedInfos(AbstractDatasetInfos):
    def __init__(self, datamodule, cfg):
        # basic settings
        self.name = "sog_nlst_combined"
        self.is_molecular = False  # Hardware graphs, not molecular

        # statistics
        self.statistics = datamodule.statistics

        # NLST node types: 24 (main input)
        num_nlst_node_types = 24
        # SOG node types: 11 (condition)
        num_sog_node_types = 11

        # Create encoder/decoder for NLST node types (main input)
        self.atom_encoder = {i: i for i in range(num_nlst_node_types)}
        self.atom_decoder = [i for i in range(num_nlst_node_types)]

        # Create encoder/decoder for SOG node types (condition)
        self.sog_atom_encoder = {i: i for i in range(num_sog_node_types)}
        self.sog_atom_decoder = [i for i in range(num_sog_node_types)]

        super().complete_infos(datamodule.statistics, self.atom_encoder)

        # Use actual edge type statistics from training data
        # This should be [prob_no_edge, prob_edge] from the statistics
        self.edge_types = datamodule.statistics["train"].bond_types
        self.num_edge_types = len(self.edge_types)

        # dimensions settings - force 2 edge types
        self.output_dims = PlaceHolder(
            X=num_nlst_node_types, E=2, y=0
        )
        # Condition dimensions (SOG) - same as main input
        self.condition_dims = PlaceHolder(
            X=num_sog_node_types, E=2, y=0
        )

        # Force correct num_node_types
        self.num_node_types = num_nlst_node_types
        self.num_sog_node_types = num_sog_node_types
        # Keep num_edge_types = 2

        # No special weights for hardware graphs
        self.atom_weights = None
        self.max_weight = None

    def to_one_hot(self, data):
        """
        Convert discrete features to one-hot encoding.
        Both main input (NLST) and condition (SOG) are converted to one-hot.
        Assumes x_sog always exists.
        """
        one_hot_data = data.clone()

        # Main input: NLST (convert to one-hot)
        one_hot_data.x = torch.nn.functional.one_hot(
            data.x, num_classes=self.num_node_types
        ).float()

        # Condition: SOG (convert to one-hot, always exists)
        if isinstance(one_hot_data.x_sog, list):
            # Batch case: convert each element and concatenate
            one_hot_data.x_sog = torch.cat([
                torch.nn.functional.one_hot(
                    x_sog_item, num_classes=self.num_sog_node_types
                ).float()
                for x_sog_item in one_hot_data.x_sog
            ], dim=0)
        else:
            # Single tensor: convert to one-hot
            one_hot_data.x_sog = torch.nn.functional.one_hot(
                one_hot_data.x_sog, num_classes=self.num_sog_node_types
            ).float()

        # Main input edge attributes (convert to one-hot)
        one_hot_data.edge_attr = torch.nn.functional.one_hot(
            data.edge_attr, num_classes=self.num_edge_types
        ).float()

        # Condition SOG edge attributes (convert to one-hot, must exist)
        assert hasattr(one_hot_data, 'edge_attr_sog'), (
            "edge_attr_sog must exist in data"
        )
        assert one_hot_data.edge_attr_sog is not None, (
            "edge_attr_sog must not be None"
        )

        if isinstance(one_hot_data.edge_attr_sog, list):
            # Batch case: convert each element and concatenate
            one_hot_data.edge_attr_sog = torch.cat([
                torch.nn.functional.one_hot(
                    edge_attr_item, num_classes=self.num_edge_types
                ).float()
                for edge_attr_item in one_hot_data.edge_attr_sog
            ], dim=0)
        else:
            # Single tensor: convert to one-hot
            one_hot_data.edge_attr_sog = torch.nn.functional.one_hot(
                one_hot_data.edge_attr_sog, num_classes=self.num_edge_types
            ).float()

        return one_hot_data

    def to_one_hot_condition(self, x_sog):
        """
        Convert condition (SOG) discrete features to one-hot encoding.
        """
        return torch.nn.functional.one_hot(
            x_sog, num_classes=self.num_sog_node_types
        ).float()
