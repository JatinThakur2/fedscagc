"""
FedProx: Federated Optimization in Heterogeneous Networks
Li et al., MLSys 2020.

Adds a proximal term ||w - w_global||^2 to each client's local loss.
"""

import copy
import torch
import numpy as np
from algorithms.base import BaseFLAlgorithm
from utils.compression import (compute_model_delta, average_model_deltas,
                                add_model_deltas, uncompressed_comm_bytes)


class FedProx(BaseFLAlgorithm):
    """FedProx with proximal regularization."""

    def __init__(self, config, model, client_loaders, test_loader, device='cuda'):
        super().__init__(config, model, client_loaders, test_loader, device)
        self.mu = config.get("fedprox_mu", 0.01)

    def _modify_loss(self, loss, local_model, global_state, extra_info):
        """Add proximal term: mu/2 * ||w - w_global||^2."""
        proximal_term = 0.0
        for name, param in local_model.named_parameters():
            global_param = global_state[name].to(self.device)
            proximal_term += (param - global_param).pow(2).sum()
        loss = loss + (self.mu / 2.0) * proximal_term
        return loss

    def run_round(self, round_num):
        global_state = self.get_global_state()
        selected_clients = self.sample_clients(seed=round_num)

        client_deltas = []
        client_weights = []
        total_loss = 0.0
        total_samples = 0

        buf_deltas = []
        for cid in selected_clients:
            updated_state, loss, n_samples = self.local_train(cid, global_state)
            delta = compute_model_delta(global_state, updated_state, self.param_keys)
            buf_delta = compute_model_delta(global_state, updated_state, self.buffer_keys)
            client_deltas.append(delta)
            client_weights.append(n_samples)
            buf_deltas.append(buf_delta)
            total_loss += loss * n_samples
            total_samples += n_samples

        avg_delta = average_model_deltas(client_deltas, client_weights)
        new_state = add_model_deltas(global_state, avg_delta)
        if self.buffer_keys:
            avg_buf_delta = average_model_deltas(buf_deltas, client_weights)
            new_state = add_model_deltas(new_state, avg_buf_delta)
        self.set_global_state(new_state)

        comm_bytes = len(selected_clients) * uncompressed_comm_bytes(self.global_model)
        self.decay_lr()

        return {
            "train_loss": total_loss / total_samples if total_samples > 0 else 0,
            "comm_bytes": comm_bytes,
            "compression_ratios": [1.0] * len(selected_clients),
            "divergences": [],
        }
