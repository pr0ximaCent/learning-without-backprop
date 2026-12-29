"""MNIST as plain tensors, split into train, validation and test."""

import torch
from torchvision.datasets import MNIST


def load_mnist(root="data", device="cpu", n_val=5000):
    """Return {'train': (x, y), 'val': (x, y), 'test': (x, y)}.

    The last `n_val` training images become the validation set, so the test set
    is only needed once, at the very end.
    """
    train, test = MNIST(root, train=True, download=True), MNIST(root, train=False, download=True)
    mean, std = 0.1307, 0.3081

    def prepare(images, labels):
        x = (images.float().flatten(1) / 255 - mean) / std
        return x.to(device), labels.to(device)

    return {
        "train": prepare(train.data[:-n_val], train.targets[:-n_val]),
        "val": prepare(train.data[-n_val:], train.targets[-n_val:]),
        "test": prepare(test.data, test.targets),
    }


def fake_mnist(n=512, seed=0):
    """Small random clusters with MNIST's shape. Used by the tests, never for results."""
    gen = torch.Generator().manual_seed(seed)
    centres = torch.randn(10, 784, generator=gen)

    def make(count):
        y = torch.randint(0, 10, (count,), generator=gen)
        return centres[y] + 0.5 * torch.randn(count, 784, generator=gen), y

    return {"train": make(n), "val": make(n // 4), "test": make(n // 4)}
