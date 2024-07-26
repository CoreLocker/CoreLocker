"""Evaluate top-1 accuracy before extraction, without the access key, and after authorized restoration.

Usage:
    python -m corelocker.evaluate CIFAR-10 VGG-19
    python -m corelocker.evaluate CIFAR-10 DenseNet-40 --ratio 0.05 --ratio-of weights
    python -m corelocker.evaluate --all
"""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .core import extract, resolve_layers, restore, weight_param_name
from .data import IMAGES, images
from .models import NETWORKS


def default_device(requested="auto"):
    """Select execution device: explicit value, or best available among CUDA, MPS, and CPU."""
    if requested and requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def accuracy(model, loader, device):
    """Sample-weighted top-1 accuracy in percent."""
    was_training = model.training
    model.eval()
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += len(y)
    if was_training:
        model.train()
    if total == 0:
        raise ValueError("evaluation loader yielded zero samples")
    return 100.0 * correct / total


def evaluate(
    model,
    loader,
    device,
    *,
    ratio=0.05,
    trials=5,
    seed=0,
    unit=None,
    scope="global",
    ratio_of="weights",
    feature_maps="kept",
):
    """Evaluate original, degraded, and restored accuracy on ``model`` along with key parameter shares."""
    if trials < 1:
        raise ValueError(f"trials must be at least 1, got {trials}")
    named_params = dict(model.named_parameters())
    total_params = sum(p.numel() for p in named_params.values())
    listed_weights = sum(named_params[weight_param_name(named_params, spec.name)].numel() for spec in resolve_layers(model))
    orig = accuracy(model, loader, device)

    def run_indicator(indicator, n_trials=1):
        gen = torch.Generator().manual_seed(seed) if indicator == "random" else None
        opts = dict(scope=scope, ratio_of=ratio_of, feature_maps=feature_maps)
        if indicator != "scale":
            opts["unit"] = unit
            opts["generator"] = gen
        acc_sum = 0.0
        key_elems = 0
        for _ in range(n_trials):
            key = extract(model, indicator, ratio, **opts)
            acc_sum += accuracy(model, loader, device)
            key_elems = sum(len(pos) for pos, _ in key.values())
            restore(model, key)
        restored_acc = accuracy(model, loader, device)
        return {
            "acc": acc_sum / n_trials,
            "restored": restored_acc,
            "share_all": 100.0 * key_elems / total_params,
            "share_listed": 100.0 * key_elems / listed_weights if listed_weights else 0.0,
        }

    return {
        "original": orig,
        "random": run_indicator("random", trials),
        "l1": run_indicator("l1", 1),
        "scale": run_indicator("scale", 1),
    }


def format_report(dataset, network, checkpoint, result, trials):
    """Format an evaluation report for one checkpoint."""
    lines = [f"{dataset} / {network}  ({checkpoint})"]
    lines.append(f"  Original              {result['original']:6.2f}%")
    for key, label in (
        ("random", f"Random ({trials} trials)"),
        ("l1", "CoreLocker (l1)"),
        ("scale", "CoreLocker (scale)"),
    ):
        row = result[key]
        lines.append(
            f"  {label:<21s} {row['acc']:6.2f}%   "
            f"key: {row['share_all']:5.2f}% all / {row['share_listed']:5.2f}% listed   "
            f"restored: {row['restored']:6.2f}%"
        )
    return "\n".join(lines)


def build_parser():
    parser = argparse.ArgumentParser(description="Evaluate CoreLocker extraction and restoration on checkpoints.")
    parser.add_argument("dataset", nargs="?", choices=list(IMAGES), help="Dataset name")
    parser.add_argument("network", nargs="?", choices=list(NETWORKS), help="Network name")
    parser.add_argument("--all", action="store_true", help="Evaluate all checkpoints found in --checkpoints-dir")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint path for single-model evaluation")
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--ratio", type=float, default=0.05)
    parser.add_argument("--unit", choices=("filter", "channel", "weight"), default=None)
    parser.add_argument("--scope", choices=("global", "layer"), default="global")
    parser.add_argument("--ratio-of", choices=("weights", "units"), default="weights")
    parser.add_argument("--feature-maps", choices=("kept", "removed"), default="kept")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.trials < 1:
        parser.error("--trials must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.all:
        pairs = [
            (ds, net, args.checkpoints_dir / f"{ds}_{net}.pt")
            for ds in IMAGES
            for net in NETWORKS
            if (args.checkpoints_dir / f"{ds}_{net}.pt").exists()
        ]
        if not pairs:
            raise SystemExit(f"No checkpoints found in {args.checkpoints_dir}/")
    else:
        if not args.dataset or not args.network:
            raise SystemExit("Provide DATASET and NETWORK, or pass --all.")
        ckpt = args.checkpoint or (args.checkpoints_dir / f"{args.dataset}_{args.network}.pt")
        pairs = [(args.dataset, args.network, ckpt)]

    device = default_device(args.device)
    loaders = {}
    for dataset, network, ckpt in pairs:
        if dataset not in loaders:
            test_set = images(dataset, args.data_dir, split="test")
            loaders[dataset] = list(DataLoader(test_set, batch_size=args.batch_size))
        _, _, channels, classes, _, _ = IMAGES[dataset]
        model = NETWORKS[network](channels, classes).to(device).eval()
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        result = evaluate(
            model,
            loaders[dataset],
            device,
            ratio=args.ratio,
            trials=args.trials,
            seed=args.seed,
            unit=args.unit,
            scope=args.scope,
            ratio_of=args.ratio_of,
            feature_maps=args.feature_maps,
        )
        print(format_report(dataset, network, ckpt, result, args.trials))


if __name__ == "__main__":
    main()
