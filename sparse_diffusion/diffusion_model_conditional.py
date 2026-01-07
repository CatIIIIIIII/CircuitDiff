"""
Conditional Diffusion Model that uses SOG as condition and NLST as main input.
Extends DiscreteDenoisingDiffusion to handle conditional inputs.
"""
import torch

from sparse_diffusion.diffusion_model_sparse import DiscreteDenoisingDiffusion
from sparse_diffusion.models.conditional_transformer_model import (
    ConditionalGraphTransformerConv,
)
from sparse_diffusion import utils


class ConditionalDiscreteDenoisingDiffusion(DiscreteDenoisingDiffusion):
    """
    Conditional version of DiscreteDenoisingDiffusion.
    Uses SOG as condition to generate NLST.
    """

    def __init__(
        self,
        cfg,
        dataset_infos,
        train_metrics,
        extra_features,
        domain_features,
        val_sampling_metrics,
        test_sampling_metrics,
    ):
        # Store reference to test dataset for sampling
        self._test_dataset = None

        # Initialize parent class
        super().__init__(
            cfg=cfg,
            dataset_infos=dataset_infos,
            train_metrics=train_metrics,
            extra_features=extra_features,
            domain_features=domain_features,
            val_sampling_metrics=val_sampling_metrics,
            test_sampling_metrics=test_sampling_metrics,
        )

        # Override model with conditional version
        if cfg.model.get("conditional", False):
            # Get condition dimensions from dataset_infos
            condition_dims = dataset_infos.condition_dims

            self.model = ConditionalGraphTransformerConv(
                n_layers=cfg.model.n_layers,
                input_dims=self.in_dims,  # Main input (NLST)
                condition_dims=condition_dims,  # Condition (SOG)
                hidden_dims=cfg.model.hidden_dims,
                output_dims=self.out_dims,
                sn_hidden_dim=cfg.model.sn_hidden_dim,
                output_y=cfg.model.output_y,
                dropout=cfg.model.dropout,
            )
            print(
                f"[CONDITIONAL] Using ConditionalGraphTransformerConv "
                f"with condition dims: X={condition_dims.X}, "
                f"E={condition_dims.E}"
            )

    def set_test_dataset(self, test_dataset):
        """Set reference to test dataset for conditional sampling."""
        self._test_dataset = test_dataset

    def forward_sparse(self, sparse_noisy_data):
        """
        Override forward_sparse to handle conditional input.
        Expects sparse_noisy_data to contain 'node_condition_t' for SOG.
        Handles cases where condition and main input have different
        node counts.
        """
        node = sparse_noisy_data["node_t"]  # Main input (NLST)
        edge_attr = sparse_noisy_data["edge_attr_t"].float()
        edge_index = sparse_noisy_data["edge_index_t"].to(torch.int64)
        y = sparse_noisy_data["y_t"]
        batch = sparse_noisy_data["batch"].long()

        # Get condition (SOG) - should always be in sparse_noisy_data
        node_condition = sparse_noisy_data["node_condition_t"]

        # Get SOG batch from stored information
        batch_condition = sparse_noisy_data["_condition_batch"]

        # SOG edge information must exist - allow empty tensors for unconditional case
        assert "edge_index_sog_t" in sparse_noisy_data, "edge_index_sog_t must be in sparse_noisy_data"
        assert "edge_attr_sog_t" in sparse_noisy_data, "edge_attr_sog_t must be in sparse_noisy_data"
        edge_index_sog = sparse_noisy_data["edge_index_sog_t"]
        edge_attr_sog = sparse_noisy_data["edge_attr_sog_t"]
        assert edge_index_sog is not None, "edge_index_sog_t must not be None"
        assert edge_attr_sog is not None, "edge_attr_sog_t must not be None"

        # For conditional models, we expect some condition data
        # Allow empty edge tensors for cases with no condition edges

        # Call conditional model
        if isinstance(self.model, ConditionalGraphTransformerConv):
            return self.model(
                node, node_condition, edge_attr, edge_index, y, batch,
                batch_condition=batch_condition,
                edge_index_sog=edge_index_sog,
                edge_attr_sog=edge_attr_sog,
            )
        else:
            # Fallback to non-conditional model
            return self.model(node, edge_attr, edge_index, y, batch)

    def compute_extra_data(self, sparse_noisy_data):
        """
        Override compute_extra_data to preserve condition data.
        """
        # Get condition data before calling parent method
        node_condition_t = sparse_noisy_data.get("node_condition_t", None)
        condition_batch = sparse_noisy_data.get("_condition_batch", None)
        condition_nodes_per_graph = sparse_noisy_data.get("_condition_nodes_per_graph", None)
        edge_index_sog_t = sparse_noisy_data.get("edge_index_sog_t", None)
        edge_attr_sog_t = sparse_noisy_data.get("edge_attr_sog_t", None)

        # Call parent method
        extra_sparse_noisy_data = super().compute_extra_data(sparse_noisy_data)

        # Preserve condition data - all must exist
        if node_condition_t is not None:
            extra_sparse_noisy_data["node_condition_t"] = node_condition_t
        if condition_batch is not None:
            extra_sparse_noisy_data["_condition_batch"] = condition_batch
        if condition_nodes_per_graph is not None:
            extra_sparse_noisy_data["_condition_nodes_per_graph"] = condition_nodes_per_graph
        if edge_index_sog_t is not None:
            extra_sparse_noisy_data["edge_index_sog_t"] = edge_index_sog_t
        if edge_attr_sog_t is not None:
            extra_sparse_noisy_data["edge_attr_sog_t"] = edge_attr_sog_t

        return extra_sparse_noisy_data

    def apply_sparse_noise(self, data):
        """
        Override apply_sparse_noise to add condition (SOG) to
        sparse_noisy_data. Condition is NOT noised (it's the condition,
        should remain clean). x_sog is already one-hot encoded after
        to_one_hot.
        """
        # Call parent method (applies noise to main input)
        sparse_noisy_data = super().apply_sparse_noise(data)

        # Get condition (x_sog is already one-hot encoded)
        # PyG concatenates x_sog into a single tensor
        x_sog = data.x_sog.float()

        # Calculate condition nodes per graph for alignment
        # Use sog_num_nodes attribute if available (batch case)
        if hasattr(data, 'sog_num_nodes'):
            if isinstance(data.sog_num_nodes, torch.Tensor):
                condition_nodes_per_graph = data.sog_num_nodes.tolist()
            else:
                condition_nodes_per_graph = list(data.sog_num_nodes)
        elif isinstance(x_sog, list):
            # Fallback: if x_sog is still a list (shouldn't happen with PyG)
            condition_nodes_per_graph = [item.shape[0] for item in x_sog]
            x_sog = torch.cat(x_sog, dim=0).float()
        else:
            # Try to infer from batch structure
            # This is a fallback for when we don't have explicit node counts
            batch = sparse_noisy_data["batch"]
            unique_batches, counts = torch.unique(batch, sorted=True, return_counts=True)
            condition_nodes_per_graph = counts.tolist()

        # Build SOG batch assignment from condition_nodes_per_graph
        batch_condition = []
        for i, count in enumerate(condition_nodes_per_graph):
            batch_condition.extend([i] * count)
        batch_condition = torch.tensor(
            batch_condition, device=sparse_noisy_data["node_t"].device, dtype=torch.long
        )

        sparse_noisy_data["_condition_nodes_per_graph"] = condition_nodes_per_graph
        sparse_noisy_data["_condition_batch"] = batch_condition

        # Ensure node_condition is on the correct device
        node_condition = x_sog.to(sparse_noisy_data["node_t"].device)

        # Add to sparse_noisy_data
        sparse_noisy_data["node_condition_t"] = node_condition

        # SOG edge information must exist - no fallback allowed
        assert hasattr(data, 'edge_index_sog'), "data must have edge_index_sog attribute"
        assert data.edge_index_sog is not None, "edge_index_sog must not be None"
        assert hasattr(data, 'edge_attr_sog'), "data must have edge_attr_sog attribute"
        assert data.edge_attr_sog is not None, "edge_attr_sog must not be None"
        
        # Add SOG edge information to sparse_noisy_data
        sparse_noisy_data["edge_index_sog_t"] = data.edge_index_sog.to(
            sparse_noisy_data["node_t"].device
        )
        # edge_attr_sog is already one-hot encoded after to_one_hot
        edge_attr_sog_t = data.edge_attr_sog.float().to(
            sparse_noisy_data["node_t"].device
        )
        sparse_noisy_data["edge_attr_sog_t"] = edge_attr_sog_t

        return sparse_noisy_data

    def sample_batch(
        self,
        batch_id: int,
        batch_size: int,
        keep_chain: int,
        number_chain_steps: int,
        save_final: int,
        num_nodes=None,
        condition_data=None,
    ):
        """
        Override sample_batch to support conditional sampling.
        :param condition_data: Optional condition data (SOG) for conditional
                              generation. Should be a PyG Data/Batch object
                              with x_sog attribute.
        """
        # If no condition_data provided, use default condition (empty condition)
        # This allows the model to run in unconditional mode
        if condition_data is None:
            condition_data = None  # Will be handled below to create empty condition

        # Store condition_data for use in sample_p_zs_given_zt
        # condition_data should already be one-hot encoded from on_validation_epoch_end
        if condition_data is not None:
            if hasattr(condition_data, 'x_sog_onehot'):
                if isinstance(condition_data.x_sog_onehot, list):
                    self._current_condition = torch.cat(
                        condition_data.x_sog_onehot, dim=0
                    ).float()
                else:
                    self._current_condition = (
                        condition_data.x_sog_onehot.float()
                    )
            elif hasattr(condition_data, 'x_sog'):
                # Check if x_sog is already one-hot encoded
                if condition_data.x_sog.shape[-1] == self.dataset_info.num_sog_node_types:
                    # Already one-hot encoded
                    self._current_condition = condition_data.x_sog.float()
                else:
                    # Convert to one-hot
                    self._current_condition = (
                        self.dataset_info.to_one_hot_condition(
                            condition_data.x_sog
                        ).float()
                    )
            elif hasattr(condition_data, 'node_condition_t'):
                self._current_condition = (
                    condition_data.node_condition_t.float()
                )

            # Store condition batch structure information
            if hasattr(condition_data, 'batch') and condition_data.batch is not None:
                # Already batched data
                self._current_condition_batch = condition_data.batch.clone()
                # For batched data, we don't set _current_condition_nodes_per_graph
            elif hasattr(condition_data, 'x_sog'):
                # Single data sample - create batch tensor for single graph
                num_condition_nodes = condition_data.x_sog.shape[0]
                self._current_condition_batch = torch.zeros(num_condition_nodes, dtype=torch.long)
                self._current_condition_nodes_per_graph = [num_condition_nodes]

            # Store SOG edge information for sampling
            if hasattr(condition_data, 'edge_index_sog') and condition_data.edge_index_sog is not None:
                self._current_edge_index_sog = condition_data.edge_index_sog.clone()
            else:
                # Create empty edge index for unconditional case
                self._current_edge_index_sog = torch.zeros((2, 0), dtype=torch.long)

            if hasattr(condition_data, 'edge_attr_sog') and condition_data.edge_attr_sog is not None:
                self._current_edge_attr_sog = condition_data.edge_attr_sog.clone().float()
            else:
                # Create empty edge attributes for unconditional case
                self._current_edge_attr_sog = torch.zeros(0, self.dataset_info.num_edge_types, dtype=torch.float)
        else:
            # For unconditional generation, create empty condition data
            # This allows the model to run without any condition
            self._current_condition = torch.zeros(0, getattr(self.dataset_info, 'num_sog_node_types', 11))
            self._current_condition_batch = torch.zeros(0, dtype=torch.long)
            self._current_condition_nodes_per_graph = []
            # Empty edge information
            self._current_edge_index_sog = torch.zeros((2, 0), dtype=torch.long)
            self._current_edge_attr_sog = torch.zeros(0, self.dataset_info.num_edge_types, dtype=torch.float)

        # If condition is provided and num_nodes is not specified, use SOG node count for NLST
        if condition_data is not None and num_nodes is None and hasattr(self, '_current_condition_nodes_per_graph'):
            if self._current_condition_nodes_per_graph:
                # Use the number of nodes from the SOG condition for all graphs in the batch
                sog_node_count = self._current_condition_nodes_per_graph[0]  # Assume single condition graph
                num_nodes = torch.full((batch_size,), sog_node_count, device=self.device, dtype=torch.int)

        # Call parent method
        result = super().sample_batch(
            batch_id=batch_id,
            batch_size=batch_size,
            keep_chain=keep_chain,
            number_chain_steps=number_chain_steps,
            save_final=save_final,
            num_nodes=num_nodes,
        )

        # Clear condition after sampling
        # Note: We don't clear the condition data here since it may be needed
        # for multiple sampling calls in the same batch

        return result

    def sample_p_zs_given_zt(self, s_float, t_float, data):
        """
        Override sample_p_zs_given_zt to include node_condition_t in
        sparse_noisy_data.
        """
        # Import necessary modules
        import math
        import torch.nn.functional as F
        from sparse_diffusion.diffusion import diffusion_utils
        from sparse_diffusion.diffusion.sample_edges_utils import (
            condensed_to_matrix_index_batch,
            get_computational_graph,
            matrix_to_condensed_index_batch,
        )
        from sparse_diffusion.diffusion.sample_edges import (
            sampled_condensed_indices_uniformly,
        )
        from sparse_diffusion import utils

        node = data.node
        edge_index = data.edge_index
        edge_attr = data.edge_attr
        y = data.y
        ptr = data.ptr
        batch = data.batch

        beta_t = self.noise_schedule(t_normalized=t_float, skip=True)
        alpha_s_bar = self.noise_schedule.get_alpha_bar(
            t_normalized=s_float, skip=True
        )
        alpha_t_bar = self.noise_schedule.get_alpha_bar(
            t_normalized=t_float, skip=True
        )

        # Retrieve transitions matrix
        Qtb = self.transition_model.get_Qt_bar(alpha_t_bar, self.device)
        Qsb = self.transition_model.get_Qt_bar(alpha_s_bar, self.device)
        Qt = self.transition_model.get_Qt(beta_t, self.device)

        # Prior distribution
        p_s_and_t_given_0_X = (
            diffusion_utils.
            compute_sparse_batched_over0_posterior_distribution(
                input_data=node, batch=batch, Qt=Qt.X,
                Qsb=Qsb.X, Qtb=Qtb.X
            )
        )

        # prepare sparse information
        num_nodes = ptr.diff().long()
        num_edges = (num_nodes * (num_nodes - 1) / 2).long()
        num_edges_ptr = torch.hstack(
            [torch.tensor([0]).to(self.device), num_edges.cumsum(-1)]
        ).long()

        (
            all_condensed_index,
            all_edge_batch,
            all_edge_mask,
        ) = sampled_condensed_indices_uniformly(
            max_condensed_value=num_edges,
            num_edges_to_sample=num_edges,
            return_mask=True,
        )
        num_edges_per_loop = torch.ceil(self.edge_fraction * num_edges)
        len_loop = math.ceil(1.0 / self.edge_fraction)

        new_edge_index, new_edge_attr = (
            torch.zeros((2, 0), device=self.device, dtype=torch.long),
            torch.zeros(0, device=self.device),
        )

        # Create sparse_noisy_data with condition if available
        sparse_noisy_data = {
            "node_t": node,
            "edge_index_t": edge_index,
            "edge_attr_t": edge_attr,
            "batch": batch,
            "y_t": y,
            "ptr": ptr,
            "t_int": (t_float * self.T).int(),
            "t_float": t_float,
        }

        # Always add condition - all data has corresponding condition
        condition = self._current_condition.to(node.device)
        condition_batch = self._current_condition_batch.to(node.device)

        # Store condition batch information in sparse_noisy_data
        sparse_noisy_data["node_condition_t"] = condition
        sparse_noisy_data["_condition_nodes_per_graph"] = (
            self._current_condition_nodes_per_graph
        )
        sparse_noisy_data["_condition_batch"] = condition_batch

        # Add SOG edge information to sparse_noisy_data
        sparse_noisy_data["edge_index_sog_t"] = self._current_edge_index_sog.to(node.device)
        sparse_noisy_data["edge_attr_sog_t"] = self._current_edge_attr_sog.to(node.device).float()

        for i in range(len_loop):
            if self.autoregressive and i != 0:
                sparse_noisy_data["edge_index_t"] = new_edge_index
                sparse_noisy_data["edge_attr_t"] = new_edge_attr
                # Re-add condition with correct batch structure
                condition = self._current_condition.to(node.device)
                condition_batch = self._current_condition_batch.to(node.device)

                sparse_noisy_data["node_condition_t"] = condition
                sparse_noisy_data["_condition_nodes_per_graph"] = (
                    self._current_condition_nodes_per_graph
                )
                sparse_noisy_data["_condition_batch"] = condition_batch
                # Re-add SOG edge information
                sparse_noisy_data["edge_index_sog_t"] = self._current_edge_index_sog.to(node.device)
                sparse_noisy_data["edge_attr_sog_t"] = self._current_edge_attr_sog.to(node.device).float()

            if i == len_loop - 1:
                edges_to_consider_mask = all_edge_mask >= (
                    num_edges[all_edge_batch] -
                    num_edges_per_loop[all_edge_batch]
                )
                edges_to_keep_mask = torch.logical_and(
                    all_edge_mask >= (
                        num_edges_per_loop[all_edge_batch] * i
                    ),
                    all_edge_mask < (
                        num_edges_per_loop[all_edge_batch] * (i + 1)
                    ),
                )

                triu_query_edge_index = (
                    all_condensed_index[edges_to_consider_mask]
                )
                query_edge_batch = all_edge_batch[edges_to_consider_mask]
                condensed_query_edge_index = (
                    triu_query_edge_index + num_edges_ptr[query_edge_batch]
                )
                (condensed_query_edge_index,
                 condensed_query_edge_index_argsort) = (
                    condensed_query_edge_index.sort()
                )
                edges_to_keep_mask_sorted = (
                    edges_to_keep_mask[edges_to_consider_mask][
                        condensed_query_edge_index_argsort
                    ]
                )
            else:
                edges_to_consider_mask = torch.logical_and(
                    all_edge_mask >= (
                        num_edges_per_loop[all_edge_batch] * i
                    ),
                    all_edge_mask < (
                        num_edges_per_loop[all_edge_batch] * (i + 1)
                    ),
                )

            triu_query_edge_index = all_condensed_index[edges_to_consider_mask]
            query_edge_batch = all_edge_batch[edges_to_consider_mask]
            triu_query_edge_index = condensed_to_matrix_index_batch(
                condensed_index=triu_query_edge_index,
                num_nodes=num_nodes,
                edge_batch=query_edge_batch,
                ptr=ptr,
            ).long()

            query_mask, comp_edge_index, comp_edge_attr = (
                get_computational_graph(
                    triu_query_edge_index=triu_query_edge_index,
                    clean_edge_index=sparse_noisy_data["edge_index_t"],
                    clean_edge_attr=sparse_noisy_data["edge_attr_t"],
                )
            )

            sparse_noisy_data["comp_edge_index_t"] = comp_edge_index
            sparse_noisy_data["comp_edge_attr_t"] = comp_edge_attr
            sparse_pred = self.forward(sparse_noisy_data)

            p_s_and_t_given_0_E = (
                diffusion_utils.
                compute_sparse_batched_over0_posterior_distribution(
                    input_data=comp_edge_attr,
                    batch=batch[comp_edge_index[0]], Qt=Qt.E,
                    Qsb=Qsb.E, Qtb=Qtb.E,
                )
            )

            (
                sampled_node,
                sampled_edge_attr,
            ) = self.sample_sparse_node_edge(
                sparse_pred.node,
                sparse_pred.edge_attr[query_mask],
                p_s_and_t_given_0_X,
                p_s_and_t_given_0_E[query_mask],
            )
            new_node = sampled_node
            sampled_edge_index = comp_edge_index[:, query_mask]

            # update edges iteratively
            sampled_edge_index, sampled_edge_attr = (
                utils.undirected_to_directed(
                    sampled_edge_index, sampled_edge_attr
                )
            )

            if i == len_loop - 1:
                sampled_edge_batch = batch[sampled_edge_index[0]]
                sampled_edge_index_no_batch = (
                    sampled_edge_index - ptr[sampled_edge_batch]
                )
                sampled_condensed_edge_index = (
                    matrix_to_condensed_index_batch(
                        matrix_index=sampled_edge_index_no_batch,
                        num_nodes=num_nodes,
                        edge_batch=sampled_edge_batch,
                    )
                )
                sampled_condensed_edge_index = (
                    sampled_condensed_edge_index +
                    num_edges_ptr[sampled_edge_batch]
                )
                (sampled_condensed_edge_index,
                 sampled_condensed_edge_index_argsort) = (
                    sampled_condensed_edge_index.sort()
                )
                sampled_edge_attr = sampled_edge_attr[
                    sampled_condensed_edge_index_argsort
                ]
                sampled_edge_index = sampled_edge_index[
                    :, sampled_condensed_edge_index_argsort
                ]

                sampled_edge_attr = (
                    sampled_edge_attr[edges_to_keep_mask_sorted]
                )
                sampled_edge_index = (
                    sampled_edge_index[:, edges_to_keep_mask_sorted]
                )

            exist_edge_pos = sampled_edge_attr != 0
            new_edge_index = torch.hstack(
                [new_edge_index, sampled_edge_index[:, exist_edge_pos]]
            )
            new_edge_attr = torch.hstack(
                [new_edge_attr, sampled_edge_attr[exist_edge_pos]]
            )

        # Remove repeated edges
        new_edge_index, new_edge_attr = utils.delete_repeated_twice_edges(
            new_edge_index, new_edge_attr
        )
        # Convert to undirected
        new_edge_index, new_edge_attr = utils.to_undirected(
            new_edge_index, new_edge_attr
        )

        new_node = F.one_hot(new_node, num_classes=self.out_dims.X)
        new_edge_attr = F.one_hot(
            new_edge_attr.long(), num_classes=self.out_dims.E
        )

        # Check edge attributes are valid only if there are edges
        if new_edge_attr.numel() > 0:
            assert torch.argmax(new_edge_attr, -1).min() > 0
            assert new_edge_attr.max() < 2

        data.node = new_node
        data.edge_index = new_edge_index
        data.edge_attr = new_edge_attr

        return data

    def on_validation_epoch_end(self) -> None:
        """
        Override validation epoch end to provide condition data for sampling.
        """
        import os
        if self._test_dataset is not None:
            # Sample condition data from test dataset for validation
            import random
            random_idx = random.randint(0, len(self._test_dataset) - 1)
            condition_data = self._test_dataset[random_idx]

            # Convert condition data to one-hot encoding like training data
            condition_data = self.dataset_info.to_one_hot(condition_data)

            # Visualize the SOG condition
            # if hasattr(condition_data, 'x_sog') and hasattr(condition_data, 'edge_index_sog'):
            #     print("Visualizing SOG condition...")
            #     current_path = os.getcwd()
            #     condition_path = os.path.join(
            #         current_path,
            #         f"outputs/{self.cfg.general.name}/sog_condition/epoch{self.current_epoch}/",
            #     )
            #     try:
            #         # Create a proper batch structure for SOG data visualization
            #         from torch_geometric.data import Batch
            #         sog_batch = Batch()
            #         # Convert one-hot encoded SOG data back to discrete indices for visualization
            #         sog_node_indices = torch.argmax(condition_data.x_sog, dim=-1)
            #         # Use the same attribute names as generated graphs from diffusion
            #         # For single graph, node should be [num_nodes] not [1, num_nodes]
            #         sog_batch.node = sog_node_indices  # Discrete node type indices
            #         sog_batch.edge_index = condition_data.edge_index_sog
            #         sog_batch.edge_attr = condition_data.edge_attr_sog
            #         sog_batch.batch = torch.zeros(condition_data.x_sog.shape[0], dtype=torch.long)
            #         sog_batch.ptr = torch.tensor([0, condition_data.x_sog.shape[0]], dtype=torch.long)

            #         self.visualization_tools.visualize(
            #             condition_path,
            #             sog_batch,
            #             1,  # Save 1 graph (the condition)
            #             local_rank=self.local_rank,
            #         )
            #         print(f"SOG condition visualized and saved to {condition_path}")
            #     except Exception as e:
            #         print(f"Warning: Failed to visualize SOG condition: {e}")

            # Call parent's sampling method with condition data
            ident = 0
            samples_left_to_generate = self.cfg.general.samples_to_generate
            samples_left_to_save = self.cfg.general.samples_to_save
            chains_left_to_save = self.cfg.general.chains_to_save

            generated_graphs = []
            while samples_left_to_generate > 0:
                bs = self.cfg.train.batch_size * 2
                to_generate = min(samples_left_to_generate, bs)
                to_save = min(samples_left_to_save, bs)
                chains_save = min(chains_left_to_save, bs)

                sampled_batch = self.sample_batch(
                    batch_id=ident,
                    batch_size=to_generate,
                    save_final=to_save,
                    keep_chain=chains_save,
                    number_chain_steps=self.number_chain_steps,
                    condition_data=condition_data,  # Provide condition data
                )
                generated_graphs.append(sampled_batch)

                samples_left_to_generate -= to_generate
                samples_left_to_save -= to_save
                chains_left_to_save -= chains_save
                ident += to_generate

            # Evaluate samples
            if generated_graphs:
                generated_graphs_concat = utils.concat_sparse_graphs(generated_graphs)
                to_log, _ = self.val_sampling_metrics.compute_all_metrics(
                    generated_graphs_concat, self.current_epoch, local_rank=self.local_rank
                )

                # Log the metrics
                for key, value in to_log.items():
                    self.log(f"val_sampling/{key}", value, sync_dist=False)

            # Call parent implementation for other validation metrics (NLL, KL, etc.)
            # But skip the sampling part since we already did conditional sampling
            self.call_parent_validation_without_sampling()
        else:
            # Fallback to parent implementation if no test dataset
            super().on_validation_epoch_end()

    def call_parent_validation_without_sampling(self):
        """
        Call parent's validation epoch end logic but skip the sampling part.
        This handles NLL, KL metrics computation and logging without doing
        unconditional sampling.
        """
        # Copy the validation logic from parent class but skip sampling
        val_nll = self.val_nll.compute()
        val_x_kl = self.val_X_kl.compute() * self.T
        val_e_kl = self.val_E_kl.compute() * self.T

        metrics = [
            val_nll,
            val_x_kl,
            val_e_kl,
            self.val_X_logp.compute(),
            self.val_E_logp.compute(),
        ]

        if val_nll < self.best_nll:
            self.best_epoch = self.current_epoch
            self.best_nll = val_nll
        metrics += [self.best_epoch, self.best_nll]

        self.print(
            f"Epoch {self.current_epoch}: Val NLL {metrics[0] :.2f} -- Val Atom type KL {metrics[1] :.2f} -- ",
            f"Val Edge type KL: {metrics[2] :.2f}",
        )

        # Log val metrics with default Lightning logger
        self.log("val/epoch_NLL", val_nll, sync_dist=False, prog_bar=True)
        self.log("val/epoch_KL_X", val_x_kl, sync_dist=False, prog_bar=False)
        self.log("val/epoch_KL_E", val_e_kl, sync_dist=False, prog_bar=False)

        if val_nll < self.best_val_nll:
            self.best_val_nll = val_nll
        self.print(
            "Val loss: %.4f \t Best val loss:  %.4f\n" % (val_nll, self.best_val_nll)
        )

        self.val_counter += 1
        # Skip the sampling part that's in the parent method