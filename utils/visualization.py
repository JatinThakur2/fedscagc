"""
Visualization utilities for paper figures.
Creates publication-quality plots for accuracy, communication, convergence.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# Paper-quality plot settings
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'legend.fontsize': 10,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'font.family': 'serif',
})

# Color scheme for algorithms
ALGO_COLORS = {
    'fedavg': '#1f77b4',
    'fedprox': '#ff7f0e',
    'scaffold': '#2ca02c',
    'scaffold_m': '#d62728',
    'topk_fedavg': '#9467bd',
    'fedscagc': '#e31a1c',  # Our method in bold red
}

ALGO_LABELS = {
    'fedavg': 'FedAvg',
    'fedprox': 'FedProx',
    'scaffold': 'SCAFFOLD',
    'scaffold_m': 'SCAFFOLD-M',
    'topk_fedavg': 'TopK-FedAvg',
    'fedscagc': 'FedSCAGC (Ours)',
}

ALGO_LINESTYLES = {
    'fedavg': '--',
    'fedprox': '-.',
    'scaffold': ':',
    'scaffold_m': '--',
    'topk_fedavg': '-.',
    'fedscagc': '-',
}


def load_results(results_dir, prefix=""):
    """Load all result JSON files from a directory."""
    results = {}
    for fname in os.listdir(results_dir):
        if fname.endswith('.json') and fname.startswith(prefix):
            filepath = os.path.join(results_dir, fname)
            with open(filepath, 'r') as f:
                data = json.load(f)
            key = fname.replace('.json', '')
            results[key] = data
    return results


def plot_accuracy_vs_rounds(results_dict, title, save_path, smooth_window=5):
    """
    Plot test accuracy vs communication rounds for all algorithms.

    Args:
        results_dict: dict of algo_name -> loaded JSON data
        title: Plot title
        save_path: Where to save the figure
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    for algo_name, data in sorted(results_dict.items()):
        history = data['history']
        rounds = history['round']
        acc = history['test_accuracy']

        # Smooth for readability
        if smooth_window > 1 and len(acc) > smooth_window:
            kernel = np.ones(smooth_window) / smooth_window
            acc_smooth = np.convolve(acc, kernel, mode='valid')
            rounds_smooth = rounds[:len(acc_smooth)]
        else:
            acc_smooth = acc
            rounds_smooth = rounds

        algo_key = data.get('config', {}).get('algorithm', algo_name)
        color = ALGO_COLORS.get(algo_key, '#333333')
        label = ALGO_LABELS.get(algo_key, algo_key)
        ls = ALGO_LINESTYLES.get(algo_key, '-')

        lw = 2.5 if algo_key == 'fedscagc' else 1.5
        ax.plot(rounds_smooth, acc_smooth, color=color, label=label,
                linestyle=ls, linewidth=lw)

    ax.set_xlabel('Communication Rounds')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title(title)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path)
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_accuracy_vs_communication(results_dict, title, save_path):
    """
    Plot test accuracy vs cumulative communication cost (MB).
    This is the KEY figure showing communication efficiency.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    for algo_name, data in sorted(results_dict.items()):
        history = data['history']
        comm_mb = [b / (1024 * 1024) for b in history['cumulative_comm_bytes']]
        acc = history['test_accuracy']

        algo_key = data.get('config', {}).get('algorithm', algo_name)
        color = ALGO_COLORS.get(algo_key, '#333333')
        label = ALGO_LABELS.get(algo_key, algo_key)
        ls = ALGO_LINESTYLES.get(algo_key, '-')
        lw = 2.5 if algo_key == 'fedscagc' else 1.5

        ax.plot(comm_mb, acc, color=color, label=label,
                linestyle=ls, linewidth=lw)

    ax.set_xlabel('Cumulative Communication Cost (MB)')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title(title)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)

    fig.savefig(save_path)
    plt.close(fig)
    print(f"Saved: {save_path}")


def plot_compression_and_divergence(results_dict, title, save_path):
    """
    Plot adaptive compression ratios and divergence scores over rounds.
    Only meaningful for FedSCAGC.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for algo_name, data in results_dict.items():
        algo_key = data.get('config', {}).get('algorithm', '')
        if algo_key != 'fedscagc':
            continue

        history = data['history']
        rounds = history['round']

        # Compression ratios
        ax1.plot(rounds, history['compression_ratios'], color='#e31a1c', linewidth=1.5)
        ax1.set_xlabel('Communication Rounds')
        ax1.set_ylabel('Average Compression Ratio')
        ax1.set_title('Adaptive Compression Ratio (FedSCAGC)')
        ax1.grid(True, alpha=0.3)

        # Divergence scores
        ax2.plot(rounds, history['client_divergences'], color='#1f77b4', linewidth=1.5)
        ax2.set_xlabel('Communication Rounds')
        ax2.set_ylabel('Average Client Divergence')
        ax2.set_title('Client Gradient Divergence (FedSCAGC)')
        ax2.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    print(f"Saved: {save_path}")


def create_summary_table(results_dict, target_accuracies=None):
    """
    Create a summary table comparing all algorithms.

    Returns: string formatted as a table (for paper).
    """
    from utils.metrics import compute_rounds_to_target, compute_comm_to_target

    if target_accuracies is None:
        target_accuracies = [50.0, 60.0, 70.0]

    rows = []
    for algo_name, data in sorted(results_dict.items()):
        algo_key = data.get('config', {}).get('algorithm', algo_name)
        label = ALGO_LABELS.get(algo_key, algo_key)
        summary = data['summary']
        history = data['history']

        row = {
            'Algorithm': label,
            'Best Acc (%)': f"{summary['best_accuracy']:.2f}",
            'Final Acc (%)': f"{summary['final_accuracy']:.2f}",
            'Total Comm (MB)': f"{summary['total_comm_mb']:.1f}",
        }

        for target in target_accuracies:
            rounds = compute_rounds_to_target(history, target)
            comm = compute_comm_to_target(history, target)
            row[f'Rounds->{target}%'] = str(rounds) if rounds else '-'
            row[f'MB->{target}%'] = f"{comm:.1f}" if comm else '-'

        rows.append(row)

    # Format as text table
    if not rows:
        return "No results to display."

    headers = list(rows[0].keys())
    col_widths = {h: max(len(h), max(len(r[h]) for r in rows)) for h in headers}

    header_line = " | ".join(h.ljust(col_widths[h]) for h in headers)
    sep_line = "-+-".join("-" * col_widths[h] for h in headers)

    lines = [header_line, sep_line]
    for row in rows:
        lines.append(" | ".join(row[h].ljust(col_widths[h]) for h in headers))

    return "\n".join(lines)


def generate_all_paper_figures(results_dir, output_dir):
    """Generate all figures needed for the paper."""
    os.makedirs(output_dir, exist_ok=True)

    # Group results by dataset and alpha
    all_results = load_results(results_dir)

    groups = {}
    for key, data in all_results.items():
        config = data.get('config', {})
        dataset = config.get('dataset', 'unknown')
        alpha = config.get('alpha', 'unknown')
        group_key = f"{dataset}_alpha{alpha}"
        if group_key not in groups:
            groups[group_key] = {}
        groups[group_key][key] = data

    for group_key, group_data in groups.items():
        # Accuracy vs Rounds
        plot_accuracy_vs_rounds(
            group_data,
            f"Test Accuracy vs Rounds ({group_key})",
            os.path.join(output_dir, f"acc_vs_rounds_{group_key}.png")
        )

        # Accuracy vs Communication
        plot_accuracy_vs_communication(
            group_data,
            f"Test Accuracy vs Communication ({group_key})",
            os.path.join(output_dir, f"acc_vs_comm_{group_key}.png")
        )

        # Compression analysis
        plot_compression_and_divergence(
            group_data,
            group_key,
            os.path.join(output_dir, f"compression_{group_key}.png")
        )

        # Summary table
        table = create_summary_table(group_data)
        table_path = os.path.join(output_dir, f"table_{group_key}.txt")
        with open(table_path, 'w', encoding='utf-8') as f:
            f.write(table)
        print(f"\n{group_key} Summary:\n{table}\n")
