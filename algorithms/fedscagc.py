"""
FedSCAGC: SCAFFOLD with Adaptive Gradient Compression
(Our Proposed Method)

Key Innovation: Combines three mechanisms:
1. SCAFFOLD's control variates for client drift correction (base)
2. Adaptive per-client gradient compression where compression ratio is
   driven by each client's gradient divergence from the global model
3. Server-side momentum for accelerated convergence (post-warmup)

Core Insight: Clients with high gradient divergence (more non-IID) need
higher-fidelity updates (less compression) to preserve their informative
signal. Clients aligned with the global model can be aggressively compressed
without quality loss.

Divergence Metric: EMA of cosine distance between each client's update and
the global update direction, smoothly tracking how non-IID each client is.
"""

import copy
import torch
from algorithms.base import BaseFLAlgorithm
from utils.compression import (
    compute_model_delta, average_model_deltas, add_model_deltas,
    adaptive_compress, topk_compress, compute_gradient_divergence,
)


class FedSCAGC(BaseFLAlgorithm):
    """
    FedSCAGC: SCAFFOLD + Adaptive Gradient Compression + Server Momentum.

    Round protocol:
    1. Broadcast global model to selected clients
    2. Each client runs SCAFFOLD-corrected local SGD
    3. Compute per-client gradient divergence (cosine distance, EMA-smoothed)
    4. Adaptive Top-K compression: ratio = min + divergence*(max-min)
       with error feedback so no information is permanently lost
    5. c_deltas compressed at fixed ratio with separate error feedback
    6. Server aggregates with momentum (post-warmup) + bias correction
    7. BN running stats averaged directly (no momentum/compression)
    8. Server control variate updated: c += sum(c_delta_i) / N
    """

    def __init__(self, config, model, client_loaders, test_loader, device='cuda'):
        super().__init__(config, model, client_loaders, test_loader, device)

        # SCAFFOLD components
        self.global_lr = config.get("scaffold_global_lr", 1.0)
        self.server_control = {name: torch.zeros_like(param).to(device)
                               for name, param in self.global_model.named_parameters()}
        self.client_controls = {}
        for cid in self.client_ids:
            self.client_controls[cid] = {
                name: torch.zeros_like(param).to(device)
                for name, param in self.global_model.named_parameters()
            }

        # Momentum — default β=0.3 (warm-up ~2 rounds vs β=0.9 ~10 rounds)
        self.momentum_beta = config.get("server_momentum", 0.3)
        self.momentum_buffer = {name: torch.zeros_like(param).to(device)
                                for name, param in self.global_model.named_parameters()}
        self.momentum_step = 0   # bias-correction counter (only counts post-warmup)

        # Adaptive compression
        self.compress_min = config.get("compress_min_ratio", 0.1)
        self.compress_max = config.get("compress_max_ratio", 0.7)
        self.divergence_ema_alpha = config.get("divergence_ema", 0.3)
        self.warmup_rounds = config.get("warmup_rounds", 5)

        # c_delta compression (with error feedback to preserve SCAFFOLD correctness)
        self.c_delta_ratio = config.get("c_delta_compress_ratio", 0.3)

        # Per-client divergence trackers (-1 = not yet observed)
        self.client_divergences = {cid: -1.0 for cid in self.client_ids}

        # Global update direction for divergence computation
        self.prev_global_direction = None

        # Error feedback buffers for model delta compression
        self.error_buffers = {}
        for cid in self.client_ids:
            self.error_buffers[cid] = {
                name: torch.zeros_like(param).to(device)
                for name, param in self.global_model.named_parameters()
            }

        # Error feedback buffers for c_delta compression
        self.c_error_buffers = {}
        for cid in self.client_ids:
            self.c_error_buffers[cid] = {
                name: torch.zeros_like(param).to(device)
                for name, param in self.global_model.named_parameters()
            }

    def local_train_scaffold(self, client_id, global_state):
        """SCAFFOLD local training with control variate correction."""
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

                torch.nn.utils.clip_grad_norm_(local_model.parameters(), max_norm=10.0)

                # SCAFFOLD correction: add (c_global - c_local) to gradient
                for name, param in local_model.named_parameters():
                    if param.grad is not None:
                        param.grad.data += (c_global[name] - c_local[name])

                optimizer.step()

                total_loss += loss.item() * data.size(0)
                num_samples += data.size(0)
                num_steps += 1

        avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
        updated_state = copy.deepcopy(local_model.state_dict())

        # Update local control variate — SCAFFOLD Option II
        # c_i^+ = c_i - c + (w_before - w_after) / (K * lr)
        new_c_local = {}
        for name in global_state:
            if name in c_local:
                step_size = num_steps * self.current_lr
                new_c_local[name] = (
                    c_local[name] - c_global[name] +
                    (global_state[name].to(self.device) -
                     updated_state[name].to(self.device)) / step_size
                )

        c_delta = {name: new_c_local[name] - c_local[name] for name in new_c_local}
        self.client_controls[client_id] = new_c_local

        return updated_state, avg_loss, num_samples, c_delta

    def run_round(self, round_num):
        global_state = self.get_global_state()
        selected_clients = self.sample_clients(seed=round_num)
        is_warmup = (round_num <= self.warmup_rounds)

        # ── Phase 1: Local training ────────────────────────────────────────
        raw_deltas = {}
        raw_buf_deltas = {}
        c_deltas = {}
        client_losses = {}
        client_samples = {}

        for cid in selected_clients:
            updated_state, loss, n_samples, c_delta = \
                self.local_train_scaffold(cid, global_state)
            raw_deltas[cid] = compute_model_delta(
                global_state, updated_state, self.param_keys)
            raw_buf_deltas[cid] = compute_model_delta(
                global_state, updated_state, self.buffer_keys)
            c_deltas[cid] = c_delta
            client_losses[cid] = loss
            client_samples[cid] = n_samples

        # ── Phase 2: Divergence + adaptive compression ─────────────────────
        compressed_deltas = []
        compressed_c_deltas = []
        buf_delta_list = []
        client_weights = []
        round_comm_bytes = 0
        round_ratios = []
        round_divergences = []

        # Sub-pass A: update EMA divergences for all selected clients first
        for cid in selected_clients:
            delta = raw_deltas[cid]
            if self.prev_global_direction is not None:
                div = compute_gradient_divergence(
                    delta, self.prev_global_direction, self.device)
            else:
                div = 0.5
            old_div = self.client_divergences[cid]
            if old_div < 0:
                self.client_divergences[cid] = div
            else:
                self.client_divergences[cid] = (
                    self.divergence_ema_alpha * old_div +
                    (1 - self.divergence_ema_alpha) * div
                )

        # Sub-pass B: intra-round normalization so full [min,max] range is always used.
        # Without this, highly non-IID settings push all clients to max_ratio
        # (all have high absolute divergence), erasing the adaptive benefit.
        div_values = [self.client_divergences[cid] for cid in selected_clients]
        div_min, div_max = min(div_values), max(div_values)
        div_range = div_max - div_min

        for cid in selected_clients:
            delta = raw_deltas[cid]

            raw_div = self.client_divergences[cid]
            # Normalize within this round so most-aligned client → 0, most-divergent → 1
            if not is_warmup and div_range > 0.05:
                norm_div = (raw_div - div_min) / div_range
            else:
                norm_div = raw_div  # warmup or all-similar: use raw EMA value
            round_divergences.append(norm_div)

            # Model delta: error feedback + adaptive compression
            for name in delta:
                delta[name] = delta[name] + self.error_buffers[cid][name]

            # During warmup use max_ratio so model trains at full fidelity
            ratio_input = 1.0 if is_warmup else norm_div
            compressed_delta, model_bytes, actual_ratio = adaptive_compress(
                delta, ratio_input,
                min_ratio=self.compress_min,
                max_ratio=self.compress_max
            )
            for name in delta:
                self.error_buffers[cid][name] = delta[name] - compressed_delta[name]

            # c_delta: error feedback + fixed-ratio compression
            # Error feedback preserves SCAFFOLD correction accuracy over rounds
            c_d = c_deltas[cid]
            for name in c_d:
                c_d[name] = c_d[name] + self.c_error_buffers[cid][name]
            compressed_c_delta, c_bytes = topk_compress(c_d, self.c_delta_ratio)
            for name in c_d:
                self.c_error_buffers[cid][name] = c_d[name] - compressed_c_delta[name]

            compressed_deltas.append(compressed_delta)
            compressed_c_deltas.append(compressed_c_delta)
            buf_delta_list.append(raw_buf_deltas[cid])
            client_weights.append(client_samples[cid])
            round_comm_bytes += model_bytes + c_bytes
            round_ratios.append(actual_ratio)

        # ── Phase 3: Server aggregation ────────────────────────────────────
        avg_delta = average_model_deltas(compressed_deltas, client_weights)
        self.prev_global_direction = copy.deepcopy(avg_delta)

        if is_warmup:
            # Warmup: direct SCAFFOLD-style update (no momentum)
            # This matches SCAFFOLD's convergence trajectory in early rounds
            new_state = add_model_deltas(global_state, avg_delta,
                                         scale=self.global_lr)
        else:
            # Post-warmup: Heavy-Ball momentum (no bias correction).
            # Bias correction amplifies early noisy compressed gradients
            # (round 4: effective_lr = 1/0.7 = 1.43x), causing overshoot and
            # oscillation. Heavy-Ball is more stable for compressed FL updates:
            # step gradually builds from 0.7x to 1.0x global_lr as buffer warms up.
            self.momentum_step += 1
            for name in self.momentum_buffer:
                self.momentum_buffer[name] = (
                    self.momentum_beta * self.momentum_buffer[name] +
                    (1 - self.momentum_beta) * avg_delta[name]
                )
            new_state = add_model_deltas(global_state, self.momentum_buffer,
                                         scale=self.global_lr)

        # BN running stats: averaged directly (no momentum or compression)
        if self.buffer_keys:
            avg_buf_delta = average_model_deltas(buf_delta_list, client_weights)
            new_state = add_model_deltas(new_state, avg_buf_delta)
        self.set_global_state(new_state)

        # Server control variate — SCAFFOLD paper: c += sum(c_delta_i) / N
        for name in self.server_control:
            c_sum = sum(cd[name] for cd in compressed_c_deltas)
            self.server_control[name] += c_sum / self.num_clients

        total_loss = sum(client_losses[c] * client_samples[c] for c in selected_clients)
        total_samples = sum(client_samples[c] for c in selected_clients)

        self.decay_lr()

        return {
            "train_loss": total_loss / total_samples if total_samples > 0 else 0,
            "comm_bytes": round_comm_bytes,
            "compression_ratios": round_ratios,
            "divergences": round_divergences,
        }
