"""Reference vision architectures with explicit BatchNorm pairing via ``filters()``.

Each network implements ``filters()``, returning ``Layer`` specs that pair each convolutional layer with its adjacent
BatchNorm layer (for ``indicator="scale"``) and downstream BatchNorm channels (for ``feature_maps="removed"``).
``VGG19.filters()`` covers hidden convolutions ``conv.1`` through ``conv.15``; pass
``layers=[*model.filters(), "fc.0", "fc.1"]`` to ``corelocker.extract()`` to include the hidden fully-connected layers.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import Layer


class VGG19(nn.Module):
    """VGG-19: 16 convolutions with BN and ReLU, five max-pooling stages, and three fully-connected layers."""

    def __init__(self, channels, classes):
        super().__init__()
        widths = [64] * 2 + [128] * 2 + [256] * 4 + [512] * 8
        self.conv = nn.ModuleList(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False) for c_in, c_out in zip([channels] + widths, widths)
        )
        self.bn = nn.ModuleList(nn.BatchNorm2d(c) for c in widths)
        self.fc = nn.ModuleList([nn.Linear(512, 4096), nn.Linear(4096, 4096), nn.Linear(4096, classes)])

    def forward(self, x):
        for m in range(16):
            x = F.relu(self.bn[m](self.conv[m](x)))
            if m in (1, 3, 7, 11):
                x = F.max_pool2d(x, 2)
        x = x.amax((2, 3))
        for layer in self.fc[:-1]:
            x = F.dropout(F.relu(layer(x)), 0.5, self.training)
        return self.fc[-1](x)

    def filters(self):
        return [Layer(f"conv.{m}", f"bn.{m}", 0, ((f"bn.{m}", 0),)) for m in range(1, 16)]


class Bottleneck(nn.Module):
    """Post-activation bottleneck residual block: 1x1, 3x3, and 1x1 convolutions, each followed by BN."""

    def __init__(self, c, width, stride):
        super().__init__()
        self.conv = nn.ModuleList([
            nn.Conv2d(c, width, 1, stride, bias=False),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.Conv2d(width, 4 * width, 1, bias=False),
        ])
        self.bn = nn.ModuleList([nn.BatchNorm2d(width), nn.BatchNorm2d(width), nn.BatchNorm2d(4 * width)])
        self.shortcut = nn.Sequential()
        if c != 4 * width:
            self.shortcut = nn.Sequential(nn.Conv2d(c, 4 * width, 1, stride, bias=False), nn.BatchNorm2d(4 * width))

    def forward(self, x):
        y = F.relu(self.bn[0](self.conv[0](x)))
        y = F.relu(self.bn[1](self.conv[1](y)))
        return F.relu(self.bn[2](self.conv[2](y)) + self.shortcut(x))


class ResNet164(nn.Module):
    """ResNet-164: input convolution, three stages of 18 bottleneck blocks, global average pooling, and classifier."""

    def __init__(self, channels, classes):
        super().__init__()
        self.conv = nn.Conv2d(channels, 16, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(16)
        blocks, c = [], 16
        for width, stride in [(16, 1), (32, 2), (64, 2)]:
            for i in range(18):
                blocks.append(Bottleneck(c, width, stride if i == 0 else 1))
                c = 4 * width
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(256, classes)

    def forward(self, x):
        return self.fc(self.blocks(F.relu(self.bn(self.conv(x)))).mean((2, 3)))

    def filters(self):
        pairs = []
        for i, block in enumerate(self.blocks):
            pairs += [(f"blocks.{i}.conv.{m}", f"blocks.{i}.bn.{m}") for m in range(3)]
            if len(block.shortcut):
                pairs.append((f"blocks.{i}.shortcut.0", f"blocks.{i}.shortcut.1"))
        return [Layer(conv, bn, 0, ((bn, 0),)) for conv, bn in pairs]


class DenseNet40(nn.Module):
    """DenseNet-40 (growth rate 12): input conv, three dense blocks of 12 BN-ReLU-Conv layers joined by two transition
    layers, global average pooling, and classifier. ``bn.{m-1}`` precedes ``conv.{m}``."""

    def __init__(self, channels, classes):
        super().__init__()
        self.conv = nn.ModuleList([nn.Conv2d(channels, 16, 3, padding=1, bias=False)])
        self.bn = nn.ModuleList()
        c = 16
        for block in range(3):
            for _ in range(12):
                self.bn.append(nn.BatchNorm2d(c))
                self.conv.append(nn.Conv2d(c, 12, 3, padding=1, bias=False))
                c += 12
            self.bn.append(nn.BatchNorm2d(c))
            if block < 2:
                self.conv.append(nn.Conv2d(c, c, 1, bias=False))
        self.fc = nn.Linear(c, classes)

    def forward(self, x):
        x = self.conv[0](x)
        for m in range(1, 39):
            y = self.conv[m](F.relu(self.bn[m - 1](x)))
            x = F.avg_pool2d(y, 2) if m in (13, 26) else torch.cat([x, y], 1)
        return self.fc(F.relu(self.bn[38](x)).mean((2, 3)))

    def filters(self):
        layers = []
        for m in range(1, 39):  # output channels pass through every later BN layer up to the one behind the block
            offset = 0 if m in (13, 26) else self.conv[m].in_channels
            end = next(r for r in (13, 26, 39) if r > m)
            behind = tuple((f"bn.{r}", offset) for r in range(m, end))
            layers.append(Layer(f"conv.{m}", f"bn.{m - 1}", 1, behind))
        return layers


NETWORKS = {"DenseNet-40": DenseNet40, "ResNet-164": ResNet164, "VGG-19": VGG19}
