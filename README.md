# FedSCAGC: SCAFFOLD with Adaptive Gradient Compression for Communication-Efficient Federated Learning on Non-IID Data

## Paper: ICAN 2026

### Overview
This repository implements FedSCAGC and all baseline federated learning algorithms for the paper submitted to ICAN 2026 (6th International Conference on AI-driven Computing, Analytics and Networks).

**Key Contribution:** An adaptive per-client gradient compression scheme integrated with SCAFFOLD's control variates and server-side momentum, where compression ratio is driven by each client's gradient divergence from the global model.

### Algorithms Implemented
1. **FedAvg** - McMahan et al., AISTATS 2017
2. **FedProx** - Li et al., MLSys 2020
3. **SCAFFOLD** - Karimireddy et al., ICML 2020
4. **SCAFFOLD-M** - Cheng et al., ICLR 2024 (SCAFFOLD + Momentum)
5. **TopK-FedAvg** - FedAvg with fixed Top-K gradient compression
6. **FedSCAGC (Ours)** - SCAFFOLD + Adaptive Gradient Compression + Momentum

### Setup
```bash
pip install torch torchvision numpy matplotlib pandas seaborn tqdm --break-system-packages
```

### Usage
```bash
# Run all experiments
python main.py --run_all

# Run specific algorithm
python main.py --algorithm fedscagc --dataset cifar10 --alpha 0.1 --num_clients 50 --rounds 200

# Run with specific config
python main.py --config configs/cifar10_experiment.yaml
```

### Project Structure
```
fedscagc/
├── main.py                    # Entry point
├── configs/
│   └── experiment_config.py   # All experiment configurations
├── data/
│   └── data_loader.py         # Non-IID data partitioning (Dirichlet)
├── models/
│   └── networks.py            # CNN, ResNet-18
├── algorithms/
│   ├── base.py                # Base FL algorithm
│   ├── fedavg.py              # FedAvg
│   ├── fedprox.py             # FedProx
│   ├── scaffold.py            # SCAFFOLD
│   ├── scaffold_m.py          # SCAFFOLD with Momentum
│   ├── topk_fedavg.py         # Top-K compressed FedAvg
│   └── fedscagc.py            # Our method
├── utils/
│   ├── compression.py         # Gradient compression utilities
│   ├── metrics.py             # Tracking metrics & communication cost
│   └── visualization.py       # Plotting results
└── results/                   # Output directory
```

### Hardware Requirements
- GPU: NVIDIA RTX 3070 Ti (8GB) or equivalent
- Training is sequential per-client, so VRAM usage is minimal (~2-3GB)
- Full experiment suite: ~8-12 hours
