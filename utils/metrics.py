"""
Metrics tracking for FL experiments.
Tracks accuracy, loss, communication cost per round.
"""

import torch
import numpy as np
import json
import os
from collections import defaultdict


class MetricsTracker:
    """Track and store all experiment metrics."""

    def __init__(self, algorithm_name, config):
        self.algorithm = algorithm_name
        self.config = config
        self.history = {
            "round": [],
            "test_accuracy": [],
            "test_loss": [],
            "train_loss": [],
            "comm_cost_bytes": [],          # Per-round communication cost
            "cumulative_comm_bytes": [],     # Total communication so far
            "compression_ratios": [],        # Per-round avg compression ratio
            "client_divergences": [],        # Per-round avg divergence
        }
        self.cumulative_comm = 0
        self.best_accuracy = 0.0
        self.best_round = 0

    def log_round(self, round_num, test_acc, test_loss, train_loss,
                  comm_bytes=0, compression_ratios=None, divergences=None):
        """Log metrics for one round."""
        self.cumulative_comm += comm_bytes

        self.history["round"].append(round_num)
        self.history["test_accuracy"].append(test_acc)
        self.history["test_loss"].append(test_loss)
        self.history["train_loss"].append(train_loss)
        self.history["comm_cost_bytes"].append(comm_bytes)
        self.history["cumulative_comm_bytes"].append(self.cumulative_comm)

        avg_ratio = np.mean(compression_ratios) if compression_ratios else 1.0
        avg_div = np.mean(divergences) if divergences else 0.0
        self.history["compression_ratios"].append(avg_ratio)
        self.history["client_divergences"].append(avg_div)

        if test_acc > self.best_accuracy:
            self.best_accuracy = test_acc
            self.best_round = round_num

    def get_summary(self):
        """Get summary statistics."""
        return {
            "algorithm": self.algorithm,
            "dataset": self.config.get("dataset", ""),
            "alpha": self.config.get("alpha", ""),
            "best_accuracy": self.best_accuracy,
            "best_round": self.best_round,
            "final_accuracy": self.history["test_accuracy"][-1] if self.history["test_accuracy"] else 0,
            "total_comm_mb": self.cumulative_comm / (1024 * 1024),
            "rounds": len(self.history["round"]),
        }

    def save(self, filepath):
        """Save metrics to JSON."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        data = {
            "summary": self.get_summary(),
            "config": {k: v for k, v in self.config.items() if isinstance(v, (int, float, str, bool))},
            "history": self.history,
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    @staticmethod
    def load(filepath):
        """Load metrics from JSON."""
        with open(filepath, 'r') as f:
            return json.load(f)


def evaluate_model(model, test_loader, device='cuda'):
    """Evaluate model on test set."""
    model.eval()
    correct = 0
    total = 0
    total_loss = 0.0
    criterion = torch.nn.CrossEntropyLoss()

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            total_loss += loss.item() * data.size(0)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

    accuracy = 100.0 * correct / total
    avg_loss = total_loss / total
    return accuracy, avg_loss


def compute_rounds_to_target(history, target_accuracy):
    """Find the first round that reaches target accuracy."""
    for i, acc in enumerate(history["test_accuracy"]):
        if acc >= target_accuracy:
            return history["round"][i]
    return None  # Never reached


def compute_comm_to_target(history, target_accuracy):
    """Find cumulative communication to reach target accuracy."""
    for i, acc in enumerate(history["test_accuracy"]):
        if acc >= target_accuracy:
            return history["cumulative_comm_bytes"][i] / (1024 * 1024)  # MB
    return None
