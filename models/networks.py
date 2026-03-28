"""
Model architectures for federated learning experiments.
CNN for CIFAR-10/100 and EMNIST.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CIFAR_CNN(nn.Module):
    """
    Standard CNN for CIFAR-10/100, commonly used in FL papers.
    Architecture follows Li et al. (FedProx) and Karimireddy et al. (SCAFFOLD).
    """
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(256 * 2 * 2, 512)
        self.fc2 = nn.Linear(512, num_classes)
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))   # 32x32 -> 16x16
        x = self.pool(F.relu(self.bn2(self.conv2(x))))   # 16x16 -> 8x8
        x = self.pool(F.relu(self.bn3(self.conv3(x))))   # 8x8 -> 4x4
        x = self.pool(F.relu(self.bn4(self.conv4(x))))   # 4x4 -> 2x2
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


class EMNIST_CNN(nn.Module):
    """CNN for EMNIST/FEMNIST (single channel, 28x28)."""
    def __init__(self, num_classes=62):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(0.25)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))   # 28x28 -> 14x14
        x = self.pool(F.relu(self.bn2(self.conv2(x))))   # 14x14 -> 7x7
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x


def get_model(model_name, dataset_name):
    """Create model based on config."""
    if dataset_name in ["cifar10"]:
        num_classes = 10
    elif dataset_name in ["cifar100"]:
        num_classes = 100
    elif dataset_name in ["femnist"]:
        num_classes = 62
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    if model_name == "cnn":
        if dataset_name in ["cifar10", "cifar100"]:
            return CIFAR_CNN(num_classes=num_classes)
        elif dataset_name == "femnist":
            return EMNIST_CNN(num_classes=num_classes)
    elif model_name == "resnet18":
        from torchvision.models import resnet18
        model = resnet18(num_classes=num_classes)
        if dataset_name in ["cifar10", "cifar100"]:
            # Modify first conv for 32x32 input (no 7x7 stride-2)
            model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            model.maxpool = nn.Identity()
        return model

    raise ValueError(f"Unknown model: {model_name}")


def count_parameters(model):
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(model):
    """Get model size in MB (32-bit floats)."""
    num_params = sum(p.numel() for p in model.parameters())
    return num_params * 4 / (1024 * 1024)
