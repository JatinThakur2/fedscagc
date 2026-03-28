"""
Experiment configurations for FedSCAGC paper.
All hyperparameters and experiment settings.
"""

import os

# ============================================================
# Default Configuration
# ============================================================

DEFAULT_CONFIG = {
    # --- FL Settings ---
    "num_clients": 50,
    "clients_per_round": 10,        # C = 0.2 participation ratio
    "num_rounds": 200,
    "local_epochs": 5,              # SCAFFOLD handles drift; 5 epochs improves convergence
    "local_batch_size": 32,
    "local_lr": 0.05,               # SCAFFOLD correction neutralises drift → safe to use 5x higher LR
    "lr_decay": 0.990,              # Faster decay: 0.05*0.990^200≈0.007 (same final LR as before)
    "local_momentum": 0.0,
    "weight_decay": 0.0,

    # --- Data Settings ---
    "dataset": "cifar10",           # cifar10, cifar100, femnist
    "alpha": 0.1,                   # Dirichlet concentration (lower = more non-IID)
    "seed": 42,

    # --- Model ---
    "model": "cnn",                 # cnn or resnet18

    # --- FedProx ---
    "fedprox_mu": 0.01,             # Same as v1

    # --- SCAFFOLD ---
    "scaffold_global_lr": 1.0,      # Server learning rate for SCAFFOLD

    # --- Momentum (SCAFFOLD-M and FedSCAGC) ---
    # β=0.3 → warm-up in ~2 rounds. β=0.9 takes ~10 rounds and hurts short-run convergence.
    "server_momentum": 0.3,

    # --- Compression (TopK-FedAvg and FedSCAGC) ---
    "topk_ratio": 0.1,              # Fixed Top-K baseline: keep top 10%
    "compress_min_ratio": 0.1,      # FedSCAGC: floor same as TopK baseline
    "compress_max_ratio": 0.4,      # FedSCAGC: cap below sparse/dense break-even (ratio<0.5 = sparse cheaper)
    "divergence_ema": 0.3,          # EMA alpha (time constant ~3 rounds)
    "warmup_rounds": 3,             # 3 rounds of pure SCAFFOLD then momentum+compression
    "c_delta_compress_ratio": 0.3,  # c_delta compression ratio (with error feedback)

    # --- Device ---
    "device": "cuda",               # cuda or cpu

    # --- Output ---
    "results_dir": "results",
    "save_every": 50,               # Save checkpoint every N rounds
}


# ============================================================
# Experiment Presets
# ============================================================

def get_cifar10_experiments():
    """CIFAR-10 experiments across different non-IID levels."""
    experiments = []
    for alpha in [0.1, 0.3, 0.5, 1.0]:
        for algo in ["fedavg", "fedprox", "scaffold", "scaffold_m", "topk_fedavg", "topk_scaffold", "fedscagc"]:
            config = DEFAULT_CONFIG.copy()
            config.update({
                "dataset": "cifar10",
                "model": "cnn",
                "alpha": alpha,
                "algorithm": algo,
                "num_rounds": 200,
                "num_clients": 50,
                "clients_per_round": 10,
                "exp_name": f"cifar10_alpha{alpha}_{algo}",
            })
            experiments.append(config)
    return experiments


def get_cifar100_experiments():
    """CIFAR-100 experiments."""
    experiments = []
    for alpha in [0.1, 0.5]:
        for algo in ["fedavg", "fedprox", "scaffold", "scaffold_m", "topk_fedavg", "fedscagc"]:
            config = DEFAULT_CONFIG.copy()
            config.update({
                "dataset": "cifar100",
                "model": "cnn",  # Use larger CNN for CIFAR-100
                "alpha": alpha,
                "algorithm": algo,
                "num_rounds": 300,
                "num_clients": 50,
                "clients_per_round": 10,
                "exp_name": f"cifar100_alpha{alpha}_{algo}",
            })
            experiments.append(config)
    return experiments


def get_ablation_experiments():
    """Ablation study: effect of each component in FedSCAGC."""
    experiments = []
    # Ablation 1: SCAFFOLD only (no compression, no momentum)
    config = DEFAULT_CONFIG.copy()
    config.update({
        "dataset": "cifar10", "alpha": 0.1, "algorithm": "scaffold",
        "exp_name": "ablation_scaffold_only",
    })
    experiments.append(config)

    # Ablation 2: SCAFFOLD + fixed compression (no adaptivity, no momentum)
    config = DEFAULT_CONFIG.copy()
    config.update({
        "dataset": "cifar10", "alpha": 0.1, "algorithm": "topk_scaffold",
        "topk_ratio": 0.1,
        "exp_name": "ablation_scaffold_fixed_compress",
    })
    experiments.append(config)

    # Ablation 3: SCAFFOLD + adaptive compression (no momentum)
    # Uses FedSCAGC with server_momentum=0 (beta=0 → m = avg_delta each round)
    config = DEFAULT_CONFIG.copy()
    config.update({
        "dataset": "cifar10", "alpha": 0.1, "algorithm": "fedscagc",
        "server_momentum": 0.0,
        "exp_name": "ablation_scaffold_adaptive_no_mom",
    })
    experiments.append(config)

    # Ablation 4: Full FedSCAGC
    config = DEFAULT_CONFIG.copy()
    config.update({
        "dataset": "cifar10", "alpha": 0.1, "algorithm": "fedscagc",
        "exp_name": "ablation_fedscagc_full",
    })
    experiments.append(config)

    return experiments


def get_compression_ratio_experiments():
    """Study: effect of compression bounds on FedSCAGC."""
    experiments = []
    for max_ratio in [0.1, 0.2, 0.3, 0.5]:
        config = DEFAULT_CONFIG.copy()
        config.update({
            "dataset": "cifar10", "alpha": 0.1, "algorithm": "fedscagc",
            "compress_max_ratio": max_ratio,
            "compress_min_ratio": 0.05,
            "exp_name": f"compress_maxratio_{max_ratio}",
        })
        experiments.append(config)
    return experiments


def get_all_experiments():
    """Get all experiments for the paper."""
    all_exps = []
    all_exps.extend(get_cifar10_experiments())
    all_exps.extend(get_cifar100_experiments())
    all_exps.extend(get_ablation_experiments())
    all_exps.extend(get_compression_ratio_experiments())
    return all_exps
