"""Standard image classification datasets with training augmentations and test splits."""
import torchvision.transforms as T
from torchvision import datasets

# Dataset class, image size, input channels, classes, and per-channel training mean and std
IMAGES = {
    "Fashion-MNIST": (datasets.FashionMNIST, 28, 1, 10, (0.2860,), (0.3530,)),
    "CIFAR-10": (datasets.CIFAR10, 32, 3, 10, (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "CIFAR-100": (datasets.CIFAR100, 32, 3, 100, (0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
}


def images(name, root="data", *, split=None):
    """Load Fashion-MNIST, CIFAR-10, or CIFAR-100.

    split   ``None`` returns ``(train_set, test_set)``; ``"train"`` or ``"test"`` loads only that split.
    """
    if name not in IMAGES:
        raise ValueError(f"unknown dataset {name!r}; expected one of: {', '.join(IMAGES)}")
    if split not in (None, "train", "test"):
        raise ValueError(f"invalid split={split!r}; expected None, 'train', or 'test'")
    dataset, size, _, _, mean, std = IMAGES[name]
    test = [T.ToTensor(), T.Normalize(mean, std)]
    train = [T.RandomCrop(size, padding=4), T.RandomHorizontalFlip()] + test
    if split == "train":
        return dataset(root, True, T.Compose(train), download=True)
    if split == "test":
        return dataset(root, False, T.Compose(test), download=True)
    return (
        dataset(root, True, T.Compose(train), download=True),
        dataset(root, False, T.Compose(test), download=True),
    )
