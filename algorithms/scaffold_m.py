"""
SCAFFOLD-M: SCAFFOLD with Server-side Momentum
Based on Cheng et al., "Momentum Benefits Non-IID Federated Learning
Simply and Provably", ICLR 2024.

Adds server momentum to SCAFFOLD to accelerate convergence.
"""

import copy
import torch
import numpy as np
from algorithms.scaffold import SCAFFOLD
from utils.compression import (compute_model_delta, average_model_deltas,
                                add_model_deltas, uncompressed_comm_bytes)


class SCAFFOLD_M(SCAFFOLD):
    """SCAFFOLD with server-side momentum."""

    def __init__(self, config, model, client_loaders, test_loader, device='cuda'):
        super().__init__(config, model, client_loaders, test_loader, device)
        self.momentum_beta = config.get("server_momentum", 0.9)

        # Initialize server momentum buffer
        self.momentum_buffer = {name: torch.zeros_like(param).to(device)
                                 for name, param in self.global_model.named_parameters()}
        # Step counter for Adam-style bias correction
        self.momentum_step = 0

    def run_round(self, round_num):
        global_state = self.get_global_state()
        selected_clients = self.sample_clients(seed=round_num)

        client_deltas = []
        client_c_deltas = []
        client_weights = []
        total_loss = 0.0
        total_samples = 0

        buf_deltas = []
        for cid in selected_clients:
            updated_state, loss, n_samples, c_delta = \
                self.local_train_scaffold(cid, global_state)
            delta = compute_model_delta(global_state, updated_state, self.param_keys)
            buf_delta = compute_model_delta(global_state, updated_state, self.buffer_keys)
            client_deltas.append(delta)
            client_c_deltas.append(c_delta)
            client_weights.append(n_samples)
            buf_deltas.append(buf_delta)
            total_loss += loss * n_samples
            total_samples += n_samples

        # Aggregate model deltas (pseudo-gradient)
        avg_delta = average_model_deltas(client_deltas, client_weights)

        # Apply server momentum: m = beta * m + (1 - beta) * avg_delta
        for name in self.momentum_buffer:
            self.momentum_buffer[name] = (self.momentum_beta * self.momentum_buffer[name] +
                                           (1 - self.momentum_beta) * avg_delta[name])

        # Bias correction: m_hat = m / (1 - beta^t)
        self.momentum_step += 1
        bias_correction = 1.0 - (self.momentum_beta ** self.momentum_step)
        effective_lr = self.global_lr / bias_correction

        # Update global model (trainable params via corrected momentum)
        new_state = add_model_deltas(global_state, self.momentum_buffer,
                                      scale=effective_lr)
        # Aggregate BN running stats directly (no momentum needed for buffers)
        if self.buffer_keys:
            avg_buf_delta = average_model_deltas(buf_deltas, client_weights)
            new_state = add_model_deltas(new_state, avg_buf_delta)
        self.set_global_state(new_state)

        # Update server control variate — SCAFFOLD paper formula:
        # c^+ = c + (1/N) * sum_{i in S}(c_i^+ - c_i)
        for name in self.server_control:
            c_delta_sum = sum(cd[name] for cd in client_c_deltas)
            self.server_control[name] += c_delta_sum / self.num_clients

        # Communication cost (same as SCAFFOLD)
        model_bytes = uncompressed_comm_bytes(self.global_model)
        comm_bytes = len(selected_clients) * 2 * model_bytes

        self.decay_lr()

        return {
            "train_loss": total_loss / total_samples if total_samples > 0 else 0,
            "comm_bytes": comm_bytes,
            "compression_ratios": [1.0] * len(selected_clients),
            "divergences": [],
        }
