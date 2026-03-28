"""
Base class for Federated Learning algorithms.
All algorithms inherit from this.
"""

import torch
import torch.nn as nn
import numpy as np
import copy
from abc import ABC, abstractmethod


class BaseFLAlgorithm(ABC):
    """Base federated learning algorithm."""

    def __init__(self, config, model, client_loaders, test_loader, device='cuda'):
        self.config = config
        self.device = device
        self.global_model = model.to(device)
        self.client_loaders = client_loaders
        self.test_loader = test_loader
        self.num_clients = len(client_loaders)
        self.clients_per_round = config.get("clients_per_round", 10)
        self.local_epochs = config.get("local_epochs", 5)
        self.local_lr = config.get("local_lr", 0.01)
        self.lr_decay = config.get("lr_decay", 0.998)
        self.criterion = nn.CrossEntropyLoss()
        self.current_lr = self.local_lr
        self.client_ids = list(client_loaders.keys())

        # Trainable parameter keys (for SCAFFOLD correction, compression, momentum)
        self.param_keys = set(name for name, _ in self.global_model.named_parameters())

        # Floating-point buffer keys (BN running_mean / running_var) – these must
        # be averaged across clients each round so inference uses correct statistics.
        # num_batches_tracked (int64) is intentionally excluded.
        _sd = self.global_model.state_dict()
        self.buffer_keys = set(
            k for k, v in _sd.items()
            if k not in self.param_keys
            and isinstance(v, torch.Tensor)
            and v.is_floating_point()
        )

    def get_global_state(self):
        """Get a deep copy of global model state dict."""
        return copy.deepcopy(self.global_model.state_dict())

    def set_global_state(self, state_dict):
        """Set the global model state."""
        self.global_model.load_state_dict(state_dict)

    def sample_clients(self, seed=None):
        """Randomly sample clients for this round using an isolated RNG."""
        rng = np.random.RandomState(seed) if seed is not None else np.random
        k = min(self.clients_per_round, len(self.client_ids))
        return rng.choice(self.client_ids, size=k, replace=False).tolist()

    def local_train(self, client_id, model_state, extra_info=None):
        """
        Standard local training on a client.

        Args:
            client_id: ID of the client
            model_state: Current global model state dict
            extra_info: Algorithm-specific extra info (e.g., control variates)

        Returns:
            updated_state: Updated local model state dict
            train_loss: Average training loss
            num_samples: Number of training samples used
        """
        # Create local model
        local_model = copy.deepcopy(self.global_model)
        local_model.load_state_dict(model_state)
        local_model.train()

        optimizer = torch.optim.SGD(
            local_model.parameters(),
            lr=self.current_lr,
            momentum=self.config.get("local_momentum", 0.0),
            weight_decay=self.config.get("weight_decay", 0.0)
        )

        loader = self.client_loaders[client_id]
        total_loss = 0.0
        num_samples = 0

        for epoch in range(self.local_epochs):
            for data, target in loader:
                data, target = data.to(self.device), target.to(self.device)
                optimizer.zero_grad()
                output = local_model(data)
                loss = self.criterion(output, target)

                # Hook for algorithm-specific loss modifications
                loss = self._modify_loss(loss, local_model, model_state, extra_info)

                loss.backward()

                # Gradient clipping as safety net
                torch.nn.utils.clip_grad_norm_(local_model.parameters(), max_norm=10.0)

                # Hook for algorithm-specific gradient modifications
                self._modify_gradients(local_model, model_state, extra_info)

                optimizer.step()

                total_loss += loss.item() * data.size(0)
                num_samples += data.size(0)

        avg_loss = total_loss / num_samples if num_samples > 0 else 0.0
        updated_state = copy.deepcopy(local_model.state_dict())

        return updated_state, avg_loss, num_samples

    def _modify_loss(self, loss, local_model, global_state, extra_info):
        """Override in subclass to add proximal terms etc."""
        return loss

    def _modify_gradients(self, local_model, global_state, extra_info):
        """Override in subclass to add gradient corrections etc."""
        pass

    @abstractmethod
    def run_round(self, round_num):
        """
        Execute one round of federated learning.

        Returns:
            round_metrics: dict with keys:
                - train_loss: average training loss
                - comm_bytes: communication cost in bytes
                - compression_ratios: list of compression ratios per client
                - divergences: list of divergence scores per client
        """
        pass

    def decay_lr(self):
        """Apply learning rate decay."""
        self.current_lr *= self.lr_decay
