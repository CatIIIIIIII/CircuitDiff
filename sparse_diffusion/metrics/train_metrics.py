import torch.nn as nn
import torch.nn.functional as F
import torch

from sparse_diffusion.metrics.abstract_metrics import CrossEntropyMetric


class TrainLossDiscrete(nn.Module):
    """Train with Cross entropy"""

    def __init__(self, lambda_train, edge_fraction):
        super().__init__()
        self.node_loss = CrossEntropyMetric()
        self.edge_loss = CrossEntropyMetric()
        self.lambda_train = lambda_train
        self.lambda_train[0] = self.lambda_train[0] / edge_fraction

    def forward(self, pred, true_data, log: bool):
        device = pred.node.device if pred.node is not None else pred.edge_attr.device

        if (
            pred.node.numel() > 0
            and true_data.node.numel() > 0
            and len(pred.node.shape) == 2
            and len(true_data.node.shape) == 1
            and pred.node.size(0) == true_data.node.size(0)
        ):
            self.node_loss.update(pred.node, true_data.node)
            loss_X = F.cross_entropy(pred.node, true_data.node, reduction="mean")
        else:
            if log:
                print(
                    "Warning: Unable to compute node CE - "
                    f"pred shape {pred.node.shape if pred.node is not None else None}, "
                    f"true shape {true_data.node.shape if true_data.node is not None else None}"
                )
            loss_X = torch.zeros((), device=device)

        if pred.edge_attr.numel() > 0 and true_data.edge_attr.numel() > 0:
            self.edge_loss.update(pred.edge_attr, true_data.edge_attr)
            loss_E = F.cross_entropy(pred.edge_attr, true_data.edge_attr, reduction="mean")
        else:
            if log:
                print(
                    "Warning: Empty edge data - "
                    f"pred.edge_attr.numel(): {pred.edge_attr.numel()}, "
                    f"true.edge_attr.numel(): {true_data.edge_attr.numel()}"
                )
            loss_E = torch.zeros((), device=device)

        total_loss = loss_X + self.lambda_train[0] * loss_E
        return total_loss, loss_X.detach(), loss_E.detach()

    def reset(self):
        for metric in [self.node_loss, self.edge_loss]:
            metric.reset()

    def log_epoch_metrics(self):
        if self.node_loss.total_samples > 0:
            epoch_node_loss = self.node_loss.compute()
        else:
            epoch_node_loss = -1
        epoch_edge_loss = (
            self.edge_loss.compute() if self.edge_loss.total_samples > 0 else -1
        )

        to_log = {
            "train_epoch/x_CE": epoch_node_loss,
            "train_epoch/E_CE": epoch_edge_loss,
        }

        return to_log
