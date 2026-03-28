#!/bin/bash
# FedSCAGC Quick Start Script
# ============================
# Run this after cloning the repo on your machine with the 3070 Ti

set -e

echo "============================================"
echo "  FedSCAGC - ICAN 2026 Experiment Suite"
echo "============================================"

# Step 1: Install dependencies
echo ""
echo "[Step 1] Installing dependencies..."
pip install -r requirements.txt

# Step 2: Verify GPU
echo ""
echo "[Step 2] Checking GPU..."
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB')
"

# Step 3: Quick sanity check (5 min)
echo ""
echo "[Step 3] Running quick sanity check (~5 min)..."
python main.py --run_quick --results_dir results/quick_test

echo ""
echo "Quick test complete! Check results/quick_test/"
echo ""
echo "To run full CIFAR-10 experiments (~4-6 hours):"
echo "  python main.py --run_cifar10 --results_dir results/cifar10"
echo ""
echo "To run ALL paper experiments (~8-12 hours):"
echo "  python main.py --run_all --results_dir results/full"
echo ""
echo "To generate plots from existing results:"
echo "  python main.py --plot_only --results_dir results/cifar10"
