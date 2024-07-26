# PyTorch Demo Implementation for CoreLocker: Neuron-level Usage Control (IEEE S&P)

`extract` zeroes a small subset of significant weights and returns them as the access key; `restore` writes them back.

```python
from corelocker import extract, restore

key = extract(model, "l1", 0.05)   # or "scale"; mutates model in place
restore(model, key)
```

```bash
pip install -e ".[dev]"
pytest
python -m corelocker.train CIFAR-10 VGG-19
python -m corelocker.evaluate CIFAR-10 VGG-19
```

Datasets: `Fashion-MNIST`, `CIFAR-10`, `CIFAR-100`. Networks: `DenseNet-40`, `ResNet-164`, `VGG-19`.
