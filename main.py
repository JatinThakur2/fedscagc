"""
FedSCAGC: Main Experiment Runner
ICAN 2026 Paper

Features:
    - Auto-saves checkpoint every 5 rounds (configurable)
    - Auto-resumes from checkpoint after power cut / crash
    - Atomic writes prevent corrupted checkpoints
    - Keeps backup checkpoint in case latest gets corrupted

Usage:
    python main.py --algorithm fedscagc --dataset cifar10 --alpha 0.1
    python main.py --run_all
    python main.py --run_quick          # Quick sanity check
    python main.py --clean_checkpoints  # Delete all checkpoints
"""

import argparse
import os
import sys
import time
import copy
import json
import torch
import numpy as np
from tqdm import tqdm

# Project imports
from data.data_loader import (get_dataset, dirichlet_partition,
                               get_client_dataloaders, get_test_loader,
                               print_data_distribution)
from models.networks import get_model, count_parameters, model_size_mb
from utils.metrics import MetricsTracker, evaluate_model
from utils.checkpoint import CheckpointManager, restore_algorithm_state
from utils.visualization import generate_all_paper_figures
from configs.experiment_config import (DEFAULT_CONFIG, get_cifar10_experiments,
                                        get_cifar100_experiments,
                                        get_ablation_experiments,
                                        get_all_experiments)

# Algorithm imports
from algorithms.fedavg import FedAvg
from algorithms.fedprox import FedProx
from algorithms.scaffold import SCAFFOLD
from algorithms.scaffold_m import SCAFFOLD_M
from algorithms.topk_fedavg import TopKFedAvg
from algorithms.topk_scaffold import TopKSCAFFOLD
from algorithms.fedscagc import FedSCAGC


ALGORITHM_MAP = {
    "fedavg": FedAvg,
    "fedprox": FedProx,
    "scaffold": SCAFFOLD,
    "scaffold_m": SCAFFOLD_M,
    "topk_fedavg": TopKFedAvg,
    "topk_scaffold": TopKSCAFFOLD,
    "fedscagc": FedSCAGC,
}


def run_experiment(config):
    """
    Run a single FL experiment with automatic checkpointing and resume.

    If a checkpoint exists for this experiment, it resumes from there.
    Saves checkpoint every `checkpoint_every` rounds.
    """
    exp_name = config.get("exp_name", f"{config['dataset']}_{config['algorithm']}")
    checkpoint_every = config.get("checkpoint_every", 5)
    results_dir = config.get("results_dir", "results")
    checkpoint_dir = os.path.join(results_dir, "checkpoints")

    print(f"\n{'='*70}")
    print(f"  Experiment: {exp_name}")
    print(f"  Algorithm: {config['algorithm']} | Dataset: {config['dataset']} | "
          f"Alpha: {config['alpha']}")
    print(f"  Clients: {config['num_clients']} | Per Round: {config['clients_per_round']} | "
          f"Rounds: {config['num_rounds']}")
    print(f"  Checkpoint: every {checkpoint_every} rounds")
    print(f"{'='*70}")

    # Set seeds
    seed = config.get("seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    config["device"] = device
    print(f"  Device: {device}")

    # ── Load data ──────────────────────────────────────────────────────
    print("\n[1/4] Loading dataset and partitioning...")
    train_dataset, test_dataset, num_classes = get_dataset(config["dataset"])
    client_indices = dirichlet_partition(
        train_dataset, config["num_clients"], config["alpha"], seed=seed
    )
    print_data_distribution(client_indices, train_dataset, config["num_clients"])

    client_loaders = get_client_dataloaders(
        train_dataset, client_indices, config["local_batch_size"]
    )
    test_loader = get_test_loader(test_dataset)

    # ── Create model ───────────────────────────────────────────────────
    print("[2/4] Creating model...")
    model = get_model(config["model"], config["dataset"])
    print(f"  Model: {config['model']} | Parameters: {count_parameters(model):,} | "
          f"Size: {model_size_mb(model):.2f} MB")

    # ── Create algorithm ───────────────────────────────────────────────
    print("[3/4] Initializing algorithm...")
    algo_class = ALGORITHM_MAP.get(config["algorithm"])
    if algo_class is None:
        raise ValueError(f"Unknown algorithm: {config['algorithm']}. "
                        f"Available: {list(ALGORITHM_MAP.keys())}")
    algorithm = algo_class(config, model, client_loaders, test_loader, device)

    # ── Create metrics tracker ─────────────────────────────────────────
    tracker = MetricsTracker(config["algorithm"], config)

    # ── Check for existing checkpoint (auto-resume) ────────────────────
    ckpt_manager = CheckpointManager(checkpoint_dir, exp_name,
                                      save_every=checkpoint_every)
    start_round = 1

    if ckpt_manager.has_checkpoint():
        print("\n  Found existing checkpoint, attempting resume...")
        checkpoint = ckpt_manager.load()

        if checkpoint is not None:
            start_round = checkpoint["round_num"] + 1

            # Restore global model
            algorithm.global_model.load_state_dict(
                checkpoint["global_model_state"]
            )

            # Restore learning rate
            algorithm.current_lr = checkpoint["current_lr"]

            # Restore algorithm-specific state
            restore_algorithm_state(
                algorithm, checkpoint["algorithm_state"], device
            )

            # Restore metrics tracker
            tracker.history = checkpoint["tracker_history"]
            tracker.cumulative_comm = checkpoint["tracker_cumulative_comm"]
            tracker.best_accuracy = checkpoint["tracker_best_accuracy"]
            tracker.best_round = checkpoint["tracker_best_round"]

            print(f"  Resumed! Continuing from round {start_round} "
                  f"(best so far: {tracker.best_accuracy:.2f}%)")
        else:
            print("  Could not load checkpoint, starting fresh")

    if start_round > config["num_rounds"]:
        print(f"\n  Experiment already complete ({start_round-1} rounds done)!")
        results_path = os.path.join(results_dir, f"{exp_name}.json")
        tracker.save(results_path)
        return tracker.get_summary()

    # ── Training loop with checkpointing ───────────────────────────────
    remaining = config["num_rounds"] - start_round + 1
    print(f"\n[4/4] Training rounds {start_round} to {config['num_rounds']} "
          f"({remaining} remaining)...\n")
    start_time = time.time()

    for round_num in tqdm(range(start_round, config["num_rounds"] + 1),
                           desc=f"{config['algorithm']}", ncols=80,
                           initial=start_round - 1,
                           total=config["num_rounds"]):
        # Run one round
        round_metrics = algorithm.run_round(round_num)

        # Evaluate global model
        test_acc, test_loss = evaluate_model(
            algorithm.global_model, test_loader, device
        )

        # Log metrics
        tracker.log_round(
            round_num=round_num,
            test_acc=test_acc,
            test_loss=test_loss,
            train_loss=round_metrics["train_loss"],
            comm_bytes=round_metrics["comm_bytes"],
            compression_ratios=round_metrics.get("compression_ratios"),
            divergences=round_metrics.get("divergences"),
        )

        # Print progress every 10 rounds
        if round_num % 10 == 0 or round_num == start_round:
            comm_mb = tracker.cumulative_comm / (1024 * 1024)
            tqdm.write(
                f"  Round {round_num:4d} | "
                f"Test Acc: {test_acc:.2f}% | "
                f"Loss: {test_loss:.4f} | "
                f"Comm: {comm_mb:.1f} MB | "
                f"Best: {tracker.best_accuracy:.2f}% (R{tracker.best_round})"
            )

        # ── Save checkpoint ────────────────────────────────────────────
        if ckpt_manager.should_save(round_num):
            ckpt_manager.save(round_num, algorithm, tracker, config)

    elapsed = time.time() - start_time

    # ── Save final results ─────────────────────────────────────────────
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, f"{exp_name}.json")
    tracker.save(results_path)

    # Clean up checkpoint after successful completion
    ckpt_manager.clean()
    print(f"  Checkpoint cleaned (experiment complete)")

    # Print summary
    summary = tracker.get_summary()
    print(f"\n{'='*70}")
    print(f"  EXPERIMENT COMPLETE: {exp_name}")
    print(f"  Best Accuracy:  {summary['best_accuracy']:.2f}% (Round {summary['best_round']})")
    print(f"  Final Accuracy: {summary['final_accuracy']:.2f}%")
    print(f"  Total Comm:     {summary['total_comm_mb']:.1f} MB")
    print(f"  Wall Time:      {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"  Results saved:  {results_path}")
    print(f"{'='*70}\n")

    return summary


def run_experiment_suite(experiments, results_dir="results"):
    """Run a list of experiments sequentially with auto-resume."""
    print(f"\n{'#'*70}")
    print(f"  Running {len(experiments)} experiments (auto-resume enabled)")
    print(f"{'#'*70}")

    # Check which experiments already have final results
    completed = set()
    if os.path.exists(results_dir):
        for f in os.listdir(results_dir):
            if f.endswith('.json'):
                completed.add(f.replace('.json', ''))

    summaries = []
    for i, config in enumerate(experiments):
        config["results_dir"] = results_dir
        exp_name = config.get("exp_name", f"{config['dataset']}_{config['algorithm']}")

        # Skip already completed experiments
        if exp_name in completed:
            print(f"\n>>> Experiment {i+1}/{len(experiments)}: "
                  f"{exp_name} -- ALREADY DONE, skipping")
            try:
                with open(os.path.join(results_dir, f"{exp_name}.json")) as f:
                    data = json.load(f)
                summaries.append(data.get("summary", {}))
            except Exception:
                pass
            continue

        print(f"\n>>> Experiment {i+1}/{len(experiments)}: {exp_name}")
        try:
            summary = run_experiment(config)
            summaries.append(summary)
        except Exception as e:
            print(f"  ERROR in experiment: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Generate figures
    print("\n\nGenerating paper figures...")
    fig_dir = os.path.join(results_dir, "figures")
    generate_all_paper_figures(results_dir, fig_dir)

    print(f"\nAll {len(summaries)} experiments complete!")
    return summaries


def get_quick_config(algorithm, dataset="cifar10", alpha=0.1):
    """Quick config for sanity checking (fewer rounds, clients)."""
    config = DEFAULT_CONFIG.copy()
    config.update({
        "algorithm": algorithm,
        "dataset": dataset,
        "alpha": alpha,
        "num_clients": 10,
        "clients_per_round": 5,
        "num_rounds": 30,
        "local_epochs": 5,
        "checkpoint_every": 10,
        "exp_name": f"quick_{dataset}_alpha{alpha}_{algorithm}",
    })
    return config


def main():
    parser = argparse.ArgumentParser(description="FedSCAGC - ICAN 2026")

    # Algorithm selection
    parser.add_argument("--algorithm", type=str, default="fedscagc",
                       choices=list(ALGORITHM_MAP.keys()),
                       help="FL algorithm to run")
    parser.add_argument("--dataset", type=str, default="cifar10",
                       choices=["cifar10", "cifar100", "femnist"])
    parser.add_argument("--alpha", type=float, default=0.1,
                       help="Dirichlet concentration parameter")

    # FL settings
    parser.add_argument("--num_clients", type=int, default=50)
    parser.add_argument("--clients_per_round", type=int, default=10)
    parser.add_argument("--num_rounds", type=int, default=200)
    parser.add_argument("--local_epochs", type=int, default=5)
    parser.add_argument("--local_lr", type=float, default=0.01)
    parser.add_argument("--local_batch_size", type=int, default=32)

    # Algorithm-specific
    parser.add_argument("--fedprox_mu", type=float, default=0.01)
    parser.add_argument("--server_momentum", type=float, default=0.9)
    parser.add_argument("--topk_ratio", type=float, default=0.1)
    parser.add_argument("--compress_min_ratio", type=float, default=0.05)
    parser.add_argument("--compress_max_ratio", type=float, default=0.5)

    # Checkpoint settings
    parser.add_argument("--checkpoint_every", type=int, default=5,
                       help="Save checkpoint every N rounds (default: 5)")
    parser.add_argument("--clean_checkpoints", action="store_true",
                       help="Delete all checkpoints and start fresh")

    # Experiment modes
    parser.add_argument("--run_all", action="store_true",
                       help="Run all paper experiments")
    parser.add_argument("--run_cifar10", action="store_true",
                       help="Run CIFAR-10 experiments only")
    parser.add_argument("--run_quick", action="store_true",
                       help="Quick sanity check (few rounds)")
    parser.add_argument("--run_ablation", action="store_true",
                       help="Run ablation study")
    parser.add_argument("--plot_only", action="store_true",
                       help="Only generate plots from existing results")

    # Other
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results_dir", type=str, default="results")

    args = parser.parse_args()

    # Clean checkpoints mode
    if args.clean_checkpoints:
        ckpt_dir = os.path.join(args.results_dir, "checkpoints")
        if os.path.exists(ckpt_dir):
            import shutil
            shutil.rmtree(ckpt_dir)
            print(f"Cleaned all checkpoints in {ckpt_dir}")
        else:
            print("No checkpoints found.")
        return

    # Plot only mode
    if args.plot_only:
        fig_dir = os.path.join(args.results_dir, "figures")
        generate_all_paper_figures(args.results_dir, fig_dir)
        return

    # Run all paper experiments
    if args.run_all:
        experiments = get_all_experiments()
        for exp in experiments:
            exp["checkpoint_every"] = args.checkpoint_every
        run_experiment_suite(experiments, args.results_dir)
        return

    # Run CIFAR-10 only
    if args.run_cifar10:
        experiments = get_cifar10_experiments()
        for exp in experiments:
            exp["checkpoint_every"] = args.checkpoint_every
        run_experiment_suite(experiments, args.results_dir)
        return

    # Run ablation
    if args.run_ablation:
        experiments = get_ablation_experiments()
        for exp in experiments:
            exp["checkpoint_every"] = args.checkpoint_every
        run_experiment_suite(experiments, args.results_dir)
        return

    # Quick sanity check
    if args.run_quick:
        algos = ["fedavg", "fedprox", "scaffold", "scaffold_m",
                 "topk_fedavg", "topk_scaffold", "fedscagc"]
        experiments = [get_quick_config(a, args.dataset, args.alpha)
                      for a in algos]
        run_experiment_suite(experiments, args.results_dir)
        return

    # Single experiment
    config = DEFAULT_CONFIG.copy()
    config.update(vars(args))
    config["exp_name"] = f"{args.dataset}_alpha{args.alpha}_{args.algorithm}"
    run_experiment(config)


if __name__ == "__main__":
    main()
