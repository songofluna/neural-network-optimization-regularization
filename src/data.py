"""Fashion-MNIST loaders for training and evaluating the MLPs."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def get_fashion_mnist_loaders(data_dir=DATA_DIR, batch_size=128, seed=42):
    """Return a shuffled training loader and fixed train, dev and test loaders."""
    transform = transforms.ToTensor()
    train_full = datasets.FashionMNIST(
        root=data_dir, train=True, download=True, transform=transform
    )
    test = datasets.FashionMNIST(
        root=data_dir, train=False, download=True, transform=transform
    )
    train, dev = random_split(
        train_full, [50_000, 10_000], generator=torch.Generator().manual_seed(seed)
    )

    return (
        DataLoader(train, batch_size=batch_size, shuffle=True),
        DataLoader(train, batch_size=len(train), shuffle=False),
        DataLoader(dev, batch_size=len(dev), shuffle=False),
        DataLoader(test, batch_size=len(test), shuffle=False),
    )
