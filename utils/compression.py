"""
Gradient Compression Utilities for Federated Learning.
Implements Top-K sparsification and adaptive compression.
"""

import torch
import numpy as np


def flatten_gradients(model_delta):
    """Flatten model parameter delta dict into a single vector."""
    return torch.cat([v.flatten() for v in model_delta.values()])


def unflatten_gradients(flat_grad, reference_dict):
    """Unflatten a vector back into a dict with same structure as reference."""
    result = {}
    offset = 0
    for key, ref_tensor in reference_dict.items():
        numel = ref_tensor.numel()
        result[key] = flat_grad[offset:offset + numel].view_as(ref_tensor)
        offset += numel
    return result


def topk_compress(model_delta, ratio):
    """
    Top-K gradient sparsification.

    Args:
        model_delta: dict of parameter name -> tensor (update/gradient)
        ratio: fraction of values to keep (e.g., 0.1 = keep top 10%)

    Returns:
        compressed_delta: dict with same structure, zeros for non-top-k
        comm_bytes: estimated communication cost in bytes
    """
    flat = flatten_gradients(model_delta)
    total_elements = flat.numel()
    k = max(1, int(total_elements * ratio))

    # Get top-k values and their indices
    abs_flat = flat.abs()
    _, top_indices = torch.topk(abs_flat, k)

    # Create sparse representation
    compressed_flat = torch.zeros_like(flat)
    compressed_flat[top_indices] = flat[top_indices]

    compressed_delta = unflatten_gradients(compressed_flat, model_delta)

    # Sparse: k values (float32=4B) + k indices (int32=4B) = 8k bytes
    # Dense:  N values (float32=4B) = 4N bytes
    # Sparse is only cheaper when k < N/2 (ratio < 0.5).
    # For ratio >= 0.5 we would transmit dense in practice.
    comm_bytes = min(k * 8, total_elements * 4)

    return compressed_delta, comm_bytes


def adaptive_compress(model_delta, divergence_score, min_ratio=0.05, max_ratio=0.5):
    """
    Adaptive gradient compression based on client divergence.

    KEY INSIGHT: Clients with HIGH gradient divergence (more non-IID, updates
    differ more from global) get LESS compression (higher ratio = more values kept)
    to preserve their informative signal. Clients with LOW divergence are safe
    to compress aggressively.

    Args:
        model_delta: dict of parameter name -> tensor
        divergence_score: normalized divergence score in [0, 1]
            (0 = fully aligned with global, 1 = maximally divergent)
        min_ratio: minimum keep ratio (for low-divergence clients)
        max_ratio: maximum keep ratio (for high-divergence clients)

    Returns:
        compressed_delta: dict with same structure
        comm_bytes: estimated communication cost
        actual_ratio: the adaptive ratio used
    """
    # Linear interpolation: high divergence -> high ratio (less compression)
    actual_ratio = min_ratio + divergence_score * (max_ratio - min_ratio)
    actual_ratio = np.clip(actual_ratio, min_ratio, max_ratio)

    compressed_delta, comm_bytes = topk_compress(model_delta, actual_ratio)

    return compressed_delta, comm_bytes, actual_ratio


def compute_gradient_divergence(client_delta, global_direction, device='cuda'):
    """
    Compute normalized divergence between client update and global update direction.

    Uses cosine distance: divergence = 1 - cos_similarity(client, global)
    Range: [0, 2], normalized to [0, 1]

    Args:
        client_delta: dict of parameter deltas for this client
        global_direction: dict of the global update direction (e.g., avg of all clients)

    Returns:
        divergence: float in [0, 1]
    """
    flat_client = flatten_gradients(client_delta)
    flat_global = flatten_gradients(global_direction)

    # Handle zero vectors
    client_norm = flat_client.norm()
    global_norm = flat_global.norm()

    if client_norm < 1e-10 or global_norm < 1e-10:
        return 0.5  # Default divergence when one vector is near-zero

    cos_sim = torch.dot(flat_client, flat_global) / (client_norm * global_norm)
    cos_sim = cos_sim.clamp(-1, 1)

    # Normalize from [-1, 1] to [0, 1]
    divergence = (1 - cos_sim.item()) / 2.0

    return divergence


def get_param_keys(model):
    """Get only trainable parameter keys (excludes BatchNorm buffers etc.)."""
    return set(name for name, _ in model.named_parameters())


def compute_model_delta(model_before, model_after, param_keys=None):
    """Compute the difference: model_after - model_before.
    If param_keys is provided, only compute delta for those keys.
    """
    delta = {}
    keys = param_keys if param_keys is not None else model_before.keys()
    for key in keys:
        if key in model_before and key in model_after:
            delta[key] = model_after[key] - model_before[key]
    return delta


def add_model_deltas(base_state, delta, scale=1.0):
    """Add scaled delta to base state dict: base + scale * delta.
    Only modifies keys present in delta; copies others unchanged.
    """
    result = {}
    for key in base_state:
        if key in delta:
            result[key] = base_state[key] + scale * delta[key]
        else:
            result[key] = base_state[key]
    return result


def average_model_deltas(deltas, weights=None):
    """Weighted average of multiple model deltas."""
    if not deltas:
        return {}
    if weights is None:
        weights = [1.0 / len(deltas)] * len(deltas)
    else:
        total = sum(weights)
        weights = [w / total for w in weights]

    avg_delta = {}
    for key in deltas[0]:
        avg_delta[key] = sum(w * d[key] for w, d in zip(weights, deltas))
    return avg_delta


def model_l2_norm(state_dict):
    """Compute L2 norm of all parameters."""
    return torch.sqrt(sum(v.float().pow(2).sum() for v in state_dict.values())).item()


def uncompressed_comm_bytes(model):
    """Full model communication cost in bytes (float32)."""
    return sum(p.numel() for p in model.parameters()) * 4
