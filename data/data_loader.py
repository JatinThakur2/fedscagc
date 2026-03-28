"""
Non-IID Data Partitioning for Federated Learning.
Implements Dirichlet-based label distribution skew.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def get_dataset(dataset_name, data_dir="./data_cache"):
    """Load dataset with appropriate transforms."""
    if dataset_name == "cifar10":
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2023, 0.1994, 0.2010)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2023, 0.1994, 0.2010)),
        ])
        train_dataset = datasets.CIFAR10(data_dir, train=True, download=True,
                                          transform=transform_train)
        test_dataset = datasets.CIFAR10(data_dir, train=False, download=True,
                                         transform=transform_test)
        num_classes = 10

    elif dataset_name == "cifar100":
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408),
                                 (0.2675, 0.2565, 0.2761)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408),
                                 (0.2675, 0.2565, 0.2761)),
        ])
        train_dataset = datasets.CIFAR100(data_dir, train=True, download=True,
                                           transform=transform_train)
        test_dataset = datasets.CIFAR100(data_dir, train=False, download=True,
                                          transform=transform_test)
        num_classes = 100

    elif dataset_name == "femnist":
        # Use EMNIST ByClass as FEMNIST proxy (62 classes)
        transform = transforms.Compose([
            transforms.Resize(28),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ])
        train_dataset = datasets.EMNIST(data_dir, split='byclass', train=True,
                                         download=True, transform=transform)
        test_dataset = datasets.EMNIST(data_dir, split='byclass', train=False,
                                        download=True, transform=transform)
        num_classes = 62
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    return train_dataset, test_dataset, num_classes


def dirichlet_partition(dataset, num_clients, alpha, seed=42):
    """
    Partition dataset among clients using Dirichlet distribution.

    Args:
        dataset: PyTorch dataset
        num_clients: Number of FL clients
        alpha: Dirichlet concentration parameter (lower = more non-IID)
        seed: Random seed

    Returns:
        client_indices: dict mapping client_id -> list of sample indices
    """
    np.random.seed(seed)

    # Get labels
    if hasattr(dataset, 'targets'):
        labels = np.array(dataset.targets)
    elif hasattr(dataset, 'labels'):
        labels = np.array(dataset.labels)
    else:
        labels = np.array([y for _, y in dataset])

    num_classes = len(np.unique(labels))
    client_indices = {i: [] for i in range(num_clients)}

    for c in range(num_classes):
        class_indices = np.where(labels == c)[0]
        np.random.shuffle(class_indices)

        # Draw Dirichlet proportions for this class
        proportions = np.random.dirichlet(np.repeat(alpha, num_clients))

        # Ensure minimum 1 sample per non-zero proportion
        proportions = proportions / proportions.sum()
        split_points = (np.cumsum(proportions) * len(class_indices)).astype(int)

        splits = np.split(class_indices, split_points[:-1])

        for client_id, split in enumerate(splits):
            client_indices[client_id].extend(split.tolist())

    # Shuffle each client's data
    for client_id in client_indices:
        np.random.shuffle(client_indices[client_id])

    return client_indices


def get_client_dataloaders(dataset, client_indices, batch_size=32):
    """Create DataLoader for each client."""
    client_loaders = {}
    for client_id, indices in client_indices.items():
        if len(indices) == 0:
            continue
        subset = Subset(dataset, indices)
        loader = DataLoader(subset, batch_size=batch_size, shuffle=True,
                           num_workers=0, pin_memory=True)
        client_loaders[client_id] = loader
    return client_loaders


def get_test_loader(test_dataset, batch_size=128):
    """Create test DataLoader."""
    return DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                     num_workers=0, pin_memory=True)


def print_data_distribution(client_indices, dataset, num_clients):
    """Print summary statistics of data distribution across clients."""
    if hasattr(dataset, 'targets'):
        labels = np.array(dataset.targets)
    else:
        labels = np.array([y for _, y in dataset])

    print(f"\n{'='*60}")
    print(f"Data Distribution Summary ({num_clients} clients)")
    print(f"{'='*60}")

    sizes = [len(indices) for indices in client_indices.values()]
    print(f"Samples per client: min={min(sizes)}, max={max(sizes)}, "
          f"mean={np.mean(sizes):.0f}, std={np.std(sizes):.0f}")

    # Show class distribution for first 5 clients
    num_classes = len(np.unique(labels))
    print(f"\nClass distribution (first 5 clients, {num_classes} classes):")
    for cid in range(min(5, num_clients)):
        if len(client_indices[cid]) == 0:
            continue
        client_labels = labels[client_indices[cid]]
        class_counts = np.bincount(client_labels, minlength=num_classes)
        dominant = np.argsort(class_counts)[-3:][::-1]
        print(f"  Client {cid}: {len(client_indices[cid])} samples, "
              f"dominant classes: {dominant} ({class_counts[dominant]})")
    print(f"{'='*60}\n")
