"""Train a target vision model and save its final-epoch checkpoint.

Usage:
    python -m corelocker.train CIFAR-10 VGG-19
    python -m corelocker.train Fashion-MNIST DenseNet-40 --workers 8 --device cuda
"""
import argparse
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from .data import IMAGES, images
from .evaluate import accuracy, default_device
from .models import NETWORKS


def build_parser():
    parser = argparse.ArgumentParser(description="Train a target network checkpoint.")
    parser.add_argument("dataset", choices=list(IMAGES), help="Dataset name")
    parser.add_argument("network", choices=list(NETWORKS), help="Network name")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8 if sys.platform.startswith("linux") else 0)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", type=Path, help="Output checkpoint path (default: checkpoints/DATASET_NETWORK.pt)")
    parser.add_argument("--device", default="auto")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.workers < 0:
        parser.error("--workers must be non-negative")
    device = default_device(args.device)
    torch.manual_seed(args.seed)

    _, _, channels, classes, _, _ = IMAGES[args.dataset]
    train_set, test_set = images(args.dataset, args.data_dir)
    model = NETWORKS[args.network](channels, classes).to(device)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    # LR 0.1 with 2 warm-up epochs at 0.01, decayed by 0.1 at 50% and 75% of epochs.
    step1, step2 = args.epochs // 2, (3 * args.epochs) // 4
    scheduler = LambdaLR(
        optimizer,
        lambda epoch: 0.1 if epoch < 2 else 1.0 if epoch < step1 else 0.1 if epoch < step2 else 0.01,
    )

    loader_kwargs = dict(batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    if args.workers > 0:
        loader_kwargs["persistent_workers"] = True
    if device.type == "cuda":
        loader_kwargs["pin_memory"] = True
    train_loader = DataLoader(train_set, **loader_kwargs)
    test_loader = DataLoader(test_set, batch_size=512)

    for epoch in range(args.epochs):
        model.train()
        loss_sum = 0.0
        seen = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            seen += len(y)
        scheduler.step()
        print(f"epoch {epoch + 1:3d}/{args.epochs}: loss {loss_sum / seen:.4f}", flush=True)

    test_acc = accuracy(model, test_loader, device)
    print(f"final test accuracy: {test_acc:.2f}%", flush=True)

    out_path = args.out or Path("checkpoints") / f"{args.dataset}_{args.network}.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_path)
    print(f"saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
