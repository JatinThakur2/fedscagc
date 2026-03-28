"""
TopK-FedAvg: Federated Averaging with Top-K Gradient Sparsification.
A standard baseline for communication-efficient FL.
Uses fixed Top-K compression with error feedback (residual accumulation).
"""

import copy
import torch
import numpy as np
from algorithms.base import BaseFLAlgorithm
from utils.compression import (compute_model_delta, average_model_deltas,
                                add_model_deltas, topk_compress,
                                uncompressed_comm_bytes)


class TopKFedAvg(BaseFLAlgorithm):
    """FedAvg with fixed Top-K gradient sparsification + error feedback."""

    def __init__(self, config, model, client_loaders, test_loader, device='cuda'):
        super().__init__(config, model, client_loaders, test_loader, device)
        self.topk_ratio = config.get("topk_ratio", 0.1)

        # Error feedback buffers (residual from compression)
        self.error_buffers = {}
        for cid in self.client_ids:
            self.error_buffers[cid] = {
                name: torch.zeros_like(param).to(device)
                for name, param in self.global_model.named_parameters()
            }

    def run_round(self, round_num):
        global_state = self.get_global_state()
        selected_clients = self.sample_clients(seed=round_num)

        compressed_deltas = []
        client_weights = []
        total_loss = 0.0
        total_samples = 0
        total_comm_bytes = 0

        buf_deltas = []
        for cid in selected_clients:
            updated_state, loss, n_samples = self.local_train(cid, global_state)
            delta = compute_model_delta(global_state, updated_state, self.param_keys)
            buf_delta = compute_model_delta(global_state, updated_state, self.buffer_keys)

            # Add error feedback from previous round
            for name in delta:
                delta[name] = delta[name] + self.error_buffers[cid][name]

            # Compress trainable param delta
            compressed_delta, comm_bytes = topk_compress(delta, self.topk_ratio)

            # Update error buffer: residual = original - compressed
            for name in delta:
                self.error_buffers[cid][name] = delta[name] - compressed_delta[name]

            compressed_deltas.append(compressed_delta)
            client_weights.append(n_samples)
            buf_deltas.append(buf_delta)
            total_loss += loss * n_samples
            total_samples += n_samples
            total_comm_bytes += comm_bytes

        avg_delta = average_model_deltas(compressed_deltas, client_weights)
        new_state = add_model_deltas(global_state, avg_delta)
        if self.buffer_keys:
            avg_buf_delta = average_model_deltas(buf_deltas, client_weights)
            new_state = add_model_deltas(new_state, avg_buf_delta)
        self.set_global_state(new_state)

        self.decay_lr()

        return {
            "train_loss": total_loss / total_samples if total_samples > 0 else 0,
            "comm_bytes": total_comm_bytes,
            "compression_ratios": [self.topk_ratio] * len(selected_clients),
            "divergences": [],
        }
