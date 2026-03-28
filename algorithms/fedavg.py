"""
FedAvg: Federated Averaging
McMahan et al., "Communication-Efficient Learning of Deep Networks from
Decentralized Data", AISTATS 2017.
"""

import copy
import numpy as np
from algorithms.base import BaseFLAlgorithm
from utils.compression import (compute_model_delta, average_model_deltas,
                                add_model_deltas, uncompressed_comm_bytes)


class FedAvg(BaseFLAlgorithm):
    """Standard Federated Averaging."""

    def __init__(self, config, model, client_loaders, test_loader, device='cuda'):
        super().__init__(config, model, client_loaders, test_loader, device)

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

        # Weighted average of deltas (trainable params)
        avg_delta = average_model_deltas(client_deltas, client_weights)

        # Update global model (params + BN running stats)
        new_state = add_model_deltas(global_state, avg_delta)
        if self.buffer_keys:
            avg_buf_delta = average_model_deltas(buf_deltas, client_weights)
            new_state = add_model_deltas(new_state, avg_buf_delta)
        self.set_global_state(new_state)

        # Communication: each client sends full model
        comm_bytes = len(selected_clients) * uncompressed_comm_bytes(self.global_model)

        self.decay_lr()

        return {
            "train_loss": total_loss / total_samples if total_samples > 0 else 0,
            "comm_bytes": comm_bytes,
            "compression_ratios": [1.0] * len(selected_clients),
            "divergences": [],
        }
