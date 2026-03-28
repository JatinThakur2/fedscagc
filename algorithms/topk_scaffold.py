"""
TopK-SCAFFOLD: SCAFFOLD with Fixed Top-K Gradient Compression.

Used as an ablation baseline to isolate the effect of adaptive compression.
Combines:
  - SCAFFOLD control variates for client drift correction
  - Fixed Top-K compression of model deltas with error feedback
  - No server momentum
"""

import torch
from algorithms.scaffold import SCAFFOLD
from utils.compression import (compute_model_delta, average_model_deltas,
                                add_model_deltas, topk_compress)


class TopKSCAFFOLD(SCAFFOLD):
    """SCAFFOLD + fixed Top-K gradient sparsification + error feedback."""

    def __init__(self, config, model, client_loaders, test_loader, device='cuda'):
        super().__init__(config, model, client_loaders, test_loader, device)
        self.topk_ratio = config.get("topk_ratio", 0.1)

        # Error feedback buffers (trainable params only)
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
        client_c_deltas = []
        client_weights = []
        buf_deltas = []
        total_loss = 0.0
        total_samples = 0
        total_comm_bytes = 0

        for cid in selected_clients:
            updated_state, loss, n_samples, c_delta = \
                self.local_train_scaffold(cid, global_state)

            delta = compute_model_delta(global_state, updated_state, self.param_keys)
            buf_delta = compute_model_delta(global_state, updated_state, self.buffer_keys)

            # Error feedback
            for name in delta:
                delta[name] = delta[name] + self.error_buffers[cid][name]

            # Fixed Top-K compression
            compressed_delta, comm_bytes = topk_compress(delta, self.topk_ratio)

            # Update error buffer
            for name in delta:
                self.error_buffers[cid][name] = delta[name] - compressed_delta[name]

            # c_deltas sent uncompressed (same reasoning as FedSCAGC)
            c_bytes = sum(v.numel() * 4 for v in c_delta.values())

            compressed_deltas.append(compressed_delta)
            client_c_deltas.append(c_delta)
            client_weights.append(n_samples)
            buf_deltas.append(buf_delta)
            total_loss += loss * n_samples
            total_samples += n_samples
            total_comm_bytes += comm_bytes + c_bytes

        # Aggregate
        avg_delta = average_model_deltas(compressed_deltas, client_weights)
        new_state = add_model_deltas(global_state, avg_delta, scale=self.global_lr)
        if self.buffer_keys:
            avg_buf_delta = average_model_deltas(buf_deltas, client_weights)
            new_state = add_model_deltas(new_state, avg_buf_delta)
        self.set_global_state(new_state)

        # Update server control variate — SCAFFOLD paper formula
        for name in self.server_control:
            c_sum = sum(cd[name] for cd in client_c_deltas)
            self.server_control[name] += c_sum / self.num_clients

        self.decay_lr()

        return {
            "train_loss": total_loss / total_samples if total_samples > 0 else 0,
            "comm_bytes": total_comm_bytes,
            "compression_ratios": [self.topk_ratio] * len(selected_clients),
            "divergences": [],
        }
