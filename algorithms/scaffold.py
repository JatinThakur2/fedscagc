"""
SCAFFOLD: Stochastic Controlled Averaging for Federated Learning
Karimireddy et al., ICML 2020.

Uses control variates to correct for client drift under non-IID data.
"""

import copy
import torch
import numpy as np
from algorithms.base import BaseFLAlgorithm
from utils.compression import (compute_model_delta, average_model_deltas,
                                add_model_deltas, uncompressed_comm_bytes)


class SCAFFOLD(BaseFLAlgorithm):
    """SCAFFOLD with control variates for drift correction."""

    def __init__(self, config, model, client_loaders, test_loader, device='cuda'):
        super().__init__(config, model, client_loaders, test_loader, device)
        self.global_lr = config.get("scaffold_global_lr", 1.0)

        # Initialize control variates
        self.server_control = {name: torch.zeros_like(param).to(device)
                               for name, param in self.global_model.named_parameters()}
        self.client_controls = {}
        for cid in self.client_ids:
            self.client_controls[cid] = {name: torch.zeros_like(param).to(device)
                                          for name, param in self.global_model.named_parameters()}

    def local_train_scaffold(self, client_id, global_state):
        """
        SCAFFOLD local training with control variate correction.
        Instead of using the base class local_train, we need custom gradient
        modification that adds (c - c_i) to gradients.
        """
        local_model = copy.deepcopy(self.global_model)
        local_model.load_state_dict(global_state)
        local_model.train()

        optimizer = torch.optim.SGD(
            local_model.parameters(),
            lr=self.current_lr,
            momentum=self.config.get("local_momentum", 0.0),
            weight_decay=self.config.get("weight_decay", 0.0)
        )

        loader = self.client_loaders[client_id]
        c_global = self.server_control
        c_local = self.client_controls[client_id]

        total_loss = 0.0
        num_samples = 0
        num_steps = 0

        for epoch in range(self.local_epochs):
            for data, target in loader:
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                output = local_model(data)
                loss = self.criterion(output, target)
                loss.backward()

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(local_model.parameters(), max_norm=10.0)

                # SCAFFOLD gradient correction: g_i - c_i + c
                for name, param in local_model.named_parameters():
                    if param.grad is not None:
                        param.grad.data += (c_global[name] - c_local[name])

                optimizer.step()

                total_loss += loss.item() * data.size(0)
                num_samples += data.size(0)
                num_steps += 1

        avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
        updated_state = copy.deepcopy(local_model.state_dict())

        # Update local control variate (Option II from paper):
        # c_i_new = c_i - c + (w_global - w_local) / (K * eta)
        new_c_local = {}
        for name in global_state:
            if name in c_local:
                step_size = num_steps * self.current_lr
                new_c_local[name] = (c_local[name] - c_global[name] +
                                     (global_state[name].to(self.device) -
                                      updated_state[name].to(self.device)) / step_size)

        # Control variate delta: c_i_new - c_i_old
        c_delta = {}
        for name in new_c_local:
            c_delta[name] = new_c_local[name] - c_local[name]

        # Store new control variate
        self.client_controls[client_id] = new_c_local

        return updated_state, avg_loss, num_samples, c_delta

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

        # Aggregate model deltas (trainable params)
        avg_delta = average_model_deltas(client_deltas, client_weights)
        new_state = add_model_deltas(global_state, avg_delta, scale=self.global_lr)
        # Aggregate BN running stats directly (no SCAFFOLD correction needed)
        if self.buffer_keys:
            avg_buf_delta = average_model_deltas(buf_deltas, client_weights)
            new_state = add_model_deltas(new_state, avg_buf_delta)
        self.set_global_state(new_state)

        # Update server control variate — SCAFFOLD paper formula:
        # c^+ = c + (1/N) * sum_{i in S}(c_i^+ - c_i)
        # N = total clients, sum is over sampled clients only (NOT divided by |S|)
        for name in self.server_control:
            c_delta_sum = sum(cd[name] for cd in client_c_deltas)
            self.server_control[name] += c_delta_sum / self.num_clients

        # Communication: model + control variates (2x model size per client)
        model_bytes = uncompressed_comm_bytes(self.global_model)
        comm_bytes = len(selected_clients) * 2 * model_bytes  # delta + c_delta

        self.decay_lr()

        return {
            "train_loss": total_loss / total_samples if total_samples > 0 else 0,
            "comm_bytes": comm_bytes,
            "compression_ratios": [1.0] * len(selected_clients),
            "divergences": [],
        }
