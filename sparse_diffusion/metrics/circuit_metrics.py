"""
Circuit-specific metrics for hardware graph generation.
Simplified version focusing on basic node and edge type metrics.
"""
import wandb
import torch
import torch.nn as nn
from torchmetrics import MetricCollection

from sparse_diffusion.metrics.abstract_metrics import CrossEntropyMetric, ProbabilityMetric


class TrainCircuitMetricsDiscrete(nn.Module):
    """Training metrics for circuit/hardware graphs."""

    def __init__(self, dataset_infos):
        super().__init__()
        self.dataset_infos = dataset_infos
        self.train_node_metrics = NodeMetricsCE(dataset_infos=dataset_infos)
        self.train_edge_metrics = EdgeMetricsCE()

    def reset(self):
        for metric in [self.train_node_metrics, self.train_edge_metrics]:
            metric.reset()

    def log_epoch_metrics(self):
        epoch_node_metrics = self.train_node_metrics.compute()
        epoch_edge_metrics = self.train_edge_metrics.compute()

        to_log = {}
        for key, val in epoch_node_metrics.items():
            to_log["train_epoch/" + key] = val.item()
        for key, val in epoch_edge_metrics.items():
            to_log["train_epoch/" + key] = val.item()
        if wandb.run:
            wandb.log(to_log, commit=False)

        for key, val in epoch_node_metrics.items():
            epoch_node_metrics[key] = val.item()
        for key, val in epoch_edge_metrics.items():
            epoch_edge_metrics[key] = val.item()

        return epoch_node_metrics, epoch_edge_metrics

    def forward(self, pred, true_data, log):
        self.train_node_metrics(pred.node, true_data.node)
        self.train_edge_metrics(pred.edge_attr, true_data.edge_attr)

        if log:
            to_log = {}
            for key, val in self.train_node_metrics.compute().items():
                to_log['train/' + key] = val.item()
            for key, val in self.train_edge_metrics.compute().items():
                to_log['train/' + key] = val.item()
            if wandb.run:
                wandb.log(to_log, commit=False)


class NodeMetricsCE(MetricCollection):
    """Cross-entropy metrics for node types in hardware graphs."""

    def __init__(self, dataset_infos):
        num_node_types = dataset_infos.num_node_types

        # Create metrics for each node type
        class_dict = {}
        for i in range(num_node_types):
            class_dict[f'CENode{i}'] = CrossEntropyMetric()

        # Add probability tracking for each node type
        for i in range(num_node_types):
            class_dict[f'ProbNode{i}'] = ProbabilityMetric()

        super().__init__(class_dict)

    def forward(self, pred, target):
        """
        pred: (bs * n, num_node_types)
        target: (bs * n, num_node_types) one-hot
        """
        # Get the class labels from one-hot encoding
        target_labels = torch.argmax(target, dim=-1)

        # Update cross-entropy for each node type
        for i in range(pred.shape[-1]):
            mask = target_labels == i
            if mask.sum() > 0:
                # Only compute CE for samples of this class
                self[f'CENode{i}'].update(pred[mask], target[mask])

            # Update probability metric
            prob = torch.softmax(pred, dim=-1)[:, i]
            self[f'ProbNode{i}'].update(prob)


class EdgeMetricsCE(MetricCollection):
    """Cross-entropy metrics for edge types in hardware graphs."""

    def __init__(self):
        # For binary edge types (0=no edge, 1=edge exists)
        # Similar to molecular bonds
        class_dict = {
            'CEEdge0': CrossEntropyMetric(),  # No edge
            'CEEdge1': CrossEntropyMetric(),  # Edge exists
            'ProbEdge0': ProbabilityMetric(),
            'ProbEdge1': ProbabilityMetric(),
        }
        super().__init__(class_dict)

    def forward(self, pred, target):
        """
        pred: (bs * n * n, num_edge_types)
        target: (bs * n * n, num_edge_types) one-hot
        """
        # Get the class labels from one-hot encoding
        target_labels = torch.argmax(target, dim=-1)

        # Update cross-entropy for each edge type
        for i in range(pred.shape[-1]):
            mask = target_labels == i
            if mask.sum() > 0:
                self[f'CEEdge{i}'].update(pred[mask], target[mask])

            # Update probability metric
            prob = torch.softmax(pred, dim=-1)[:, i]
            self[f'ProbEdge{i}'].update(prob)

