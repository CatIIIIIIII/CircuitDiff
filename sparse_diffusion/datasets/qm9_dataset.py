import os
import os.path as osp
import pathlib
import urllib.request
import urllib.error
import random

import torch
from rdkit import Chem, RDLogger
from tqdm import tqdm
import numpy as np
import pandas as pd
from torch_geometric.data import InMemoryDataset, download_url, extract_zip
from hydra.utils import get_original_cwd

from sparse_diffusion.utils import PlaceHolder
from sparse_diffusion.datasets.abstract_dataset import (
    MolecularDataModule,
    AbstractDatasetInfos,
)
from sparse_diffusion.datasets.dataset_utils import (
    load_pickle,
    save_pickle,
    mol_to_torch_geometric,
    Statistics,
    to_list,
    files_exist,
)
from sparse_diffusion.metrics.metrics_utils import compute_all_statistics


class RemoveYTransform:
    def __call__(self, data):
        data.y = torch.zeros((1, 0), dtype=torch.float)
        return data


class SelectMuTransform:
    def __call__(self, data):
        data.y = data.y[..., :1]
        return data


class SelectHOMOTransform:
    def __call__(self, data):
        data.y = data.y[..., 1:]
        return data


atom_encoder = {"H": 0, "C": 1, "N": 2, "O": 3, "F": 4}
atom_decoder = [key for key in atom_encoder.keys()]


class QM9Dataset(InMemoryDataset):
    raw_url = "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/molnet_publish/qm9.zip"
    raw_url2 = "https://ndownloader.figshare.com/files/3195404"
    processed_url = "https://data.pyg.org/datasets/qm9_v3.zip"

    def __init__(
        self,
        split,
        root,
        transform=None,
        pre_transform=None,
        pre_filter=None,
    ):
        self.split = split
        if self.split == "train":
            self.file_idx = 0
        elif self.split == "val":
            self.file_idx = 1
        else:
            self.file_idx = 2

        self.atom_encoder = atom_encoder

        super().__init__(root, transform, pre_transform, pre_filter)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

        self.statistics = Statistics(
            num_nodes=load_pickle(self.processed_paths[1]),
            node_types=torch.from_numpy(np.load(self.processed_paths[2])).float(),
            bond_types=torch.from_numpy(np.load(self.processed_paths[3])).float(),
        )
        self.smiles = load_pickle(self.processed_paths[4])

    @property
    def raw_file_names(self):
        return ["gdb9.sdf", "gdb9.sdf.csv", "uncharacterized.txt"]

    @property
    def split_file_name(self):
        return ["train.csv", "val.csv", "test.csv"]

    @property
    def split_paths(self):
        r"""The absolute filepaths that must be present in order to skip
        splitting."""
        files = to_list(self.split_file_name)
        return [osp.join(self.raw_dir, f) for f in files]

    @property
    def processed_file_names(self):
        if self.split == "train":
            return [
                "train.pt",
                "train_n.pickle",
                "train_node_types.npy",
                "train_bond_types.npy",
                "train_smiles.pickle",
            ]
        elif self.split == "val":
            return [
                "val.pt",
                "val_n.pickle",
                "val_node_types.npy",
                "val_bond_types.npy",
                "val_smiles.pickle",
            ]
        else:
            return [
                "test.pt",
                "test_n.pickle",
                "test_node_types.npy",
                "test_bond_types.npy",
                "test_smiles.pickle",
            ]

    def download(self):
        """
        Download raw qm9 files. Taken from PyG QM9 class
        """
        try:

            # Check if qm9.zip already exists (manually placed)
            qm9_zip_path = osp.join(self.raw_dir, "qm9.zip")
            if osp.exists(qm9_zip_path):
                print(f"Using existing qm9.zip file: {qm9_zip_path}")
                file_path = qm9_zip_path
            else:
                # Download if not exists
                file_path = download_url(self.raw_url, self.raw_dir)

            # Extract zip file
            extract_zip(file_path, self.raw_dir)

            # Only delete if it was downloaded (not manually placed)
            if file_path != qm9_zip_path:
                os.unlink(file_path)
            # Download figshare file with proper headers to avoid 403 error
            # If download fails, create an empty file or skip (this file is optional)
            uncharacterized_path = osp.join(self.raw_dir, "uncharacterized.txt")
            if not osp.exists(uncharacterized_path):
                temp_file_path = osp.join(self.raw_dir, "3195404")
                downloaded_file = None
                download_success = False
                try:
                    downloaded_file = download_url(self.raw_url2, self.raw_dir)
                    # download_url may return a different filename, so check what we got
                    if osp.exists(downloaded_file) and downloaded_file != temp_file_path:
                        os.rename(downloaded_file, temp_file_path)
                    if osp.exists(temp_file_path):
                        download_success = True
                except urllib.error.HTTPError as e:
                    if e.code == 403:
                        # Retry with proper User-Agent header
                        try:
                            req = urllib.request.Request(
                                self.raw_url2,
                                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
                            )
                            with urllib.request.urlopen(req) as response, open(temp_file_path, 'wb') as out_file:
                                out_file.write(response.read())
                            download_success = True
                        except (urllib.error.HTTPError, urllib.error.URLError):
                            # If download still fails, create an empty file to avoid errors
                            print("Warning: Could not download uncharacterized.txt from figshare. Creating empty file.")
                            download_success = False
                    else:
                        print("Warning: Could not download uncharacterized.txt. Creating empty file.")
                        download_success = False
                except Exception as e:
                    print(f"Warning: Error downloading uncharacterized.txt: {e}. Creating empty file.")
                    download_success = False

                # Rename the downloaded file or create empty file
                if download_success and osp.exists(temp_file_path):
                    os.rename(temp_file_path, uncharacterized_path)
                elif not osp.exists(uncharacterized_path):
                    # Create an empty file if download failed
                    with open(uncharacterized_path, 'w') as f:
                        f.write("")
        except ImportError:
            path = download_url(self.processed_url, self.raw_dir)
            extract_zip(path, self.raw_dir)
            os.unlink(path)

        if files_exist(self.split_paths):
            return

        dataset = pd.read_csv(self.raw_paths[1])

        n_samples = len(dataset)
        n_train = 100000
        n_test = int(0.1 * n_samples)
        n_val = n_samples - (n_train + n_test)

        # Shuffle dataset with df.sample, then split
        train, val, test = np.split(
            dataset.sample(frac=1, random_state=42), [n_train, n_val + n_train]
        )

        train.to_csv(os.path.join(self.raw_dir, "train.csv"))
        val.to_csv(os.path.join(self.raw_dir, "val.csv"))
        test.to_csv(os.path.join(self.raw_dir, "test.csv"))

    def process(self):
        RDLogger.DisableLog("rdApp.*")

        target_df = pd.read_csv(self.split_paths[self.file_idx], index_col=0)
        target_df.drop(columns=["mol_id"], inplace=True)

        with open(self.raw_paths[-1], "r") as f:
            skip = [int(x.split()[0]) - 1 for x in f.read().split("\n")[9:-2]]

        suppl = Chem.SDMolSupplier(self.raw_paths[0], removeHs=False, sanitize=False)
        data_list = []
        all_smiles = []
        num_errors = 0
        for i, mol in enumerate(tqdm(suppl)):
            if i in skip or i not in target_df.index:
                continue
            smiles = Chem.MolToSmiles(mol, isomericSmiles=False)
            if smiles is None:
                num_errors += 1
            else:
                all_smiles.append(smiles)

            data = mol_to_torch_geometric(mol, atom_encoder, smiles)

            if self.pre_filter is not None and not self.pre_filter(data):
                continue
            if self.pre_transform is not None:
                data = self.pre_transform(data)

            if data.edge_index.numel() > 0:
                data_list.append(data)

        statistics = compute_all_statistics(
            data_list, self.atom_encoder,
        )
        save_pickle(statistics.num_nodes, self.processed_paths[1])
        np.save(self.processed_paths[2], statistics.node_types)
        np.save(self.processed_paths[3], statistics.bond_types)
        save_pickle(set(all_smiles), self.processed_paths[4])
        torch.save(self.collate(data_list), self.processed_paths[0])
        print("Number of molecules that could not be mapped to smiles: ", num_errors)


class QM9DataModule(MolecularDataModule):
    def __init__(self, cfg):
        self.cfg = cfg
        self.datadir = cfg.dataset.datadir
        base_path = pathlib.Path(get_original_cwd()).parents[0]
        root_path = os.path.join(base_path, self.datadir)

        target = getattr(cfg.general, "guidance_target", None)
        regressor = getattr(self, "regressor", None)
        if regressor and target == "mu":
            transform = SelectMuTransform()
        elif regressor and target == "homo":
            transform = SelectHOMOTransform()
        elif regressor and target == "both":
            transform = None
        else:
            transform = RemoveYTransform()

        datasets = {
            "train": QM9Dataset(
                split="train",
                root=root_path,
                transform=RemoveYTransform(),
            ),
            "val": QM9Dataset(
                split="val",
                root=root_path,
                transform=RemoveYTransform(),
            ),
            "test": QM9Dataset(
                split="test",
                root=root_path,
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
                train_subset_size = int(original_train_size * random_subset)
                val_subset_size = int(original_val_size * random_subset)
                test_subset_size = int(original_test_size * random_subset)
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


class QM9Infos(AbstractDatasetInfos):
    def __init__(self, datamodule, cfg):
        # basic settings
        self.name = "qm9"
        self.is_molecular = True

        # statistics
        self.statistics = datamodule.statistics
        self.atom_encoder = atom_encoder
        self.atom_decoder = atom_decoder
        self.train_smiles = datamodule.train_dataset.smiles
        self.val_smiles = datamodule.val_dataset.smiles
        self.test_smiles = datamodule.test_dataset.smiles
        super().complete_infos(datamodule.statistics, self.atom_encoder)

        # dimensions settings
        self.output_dims = PlaceHolder(X=self.num_node_types, E=5, y=0)

        # special settings
        # atom_weights should match the number of node types
        # If num_node_types == 5: [H=1, C=12, N=14, O=16, F=19]
        # If num_node_types == 4: [C=12, N=14, O=16, F=19] (H removed)
        if self.num_node_types == 5:
            self.atom_weights = [1, 12, 14, 16, 19]  # H, C, N, O, F
        elif self.num_node_types == 4:
            self.atom_weights = [12, 14, 16, 19]  # C, N, O, F
        else:
            raise ValueError(f"Unexpected num_node_types: {self.num_node_types}")
        self.max_weight = 40 * 19  # Quite arbitrary
