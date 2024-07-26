"""Tests for CoreLocker extraction, restoration, network topology, edge cases, and evaluation helpers."""
from itertools import product

import numpy as np
import pytest
import torch
from torch import nn

from corelocker import Layer, extract, resolve_layers, restore
from corelocker.core import zero_out
from corelocker.evaluate import accuracy, evaluate
from corelocker.models import NETWORKS

RATIO = 0.3


class Small(nn.Module):
    """Layers of mixed shapes: conv1 has two downstream BN layers and a preceding BN; fc has no BN layer."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 4, 3)
        self.conv2 = nn.Conv2d(4, 5, 1)
        self.fc = nn.Linear(5, 6)
        self.bn0 = nn.BatchNorm2d(3)
        self.bn1 = nn.BatchNorm2d(4)
        self.bn2 = nn.BatchNorm2d(9)
        for bn in (self.bn0, self.bn1, self.bn2):
            nn.init.uniform_(bn.weight, -1, 1)
            nn.init.uniform_(bn.bias)

    def filters(self):
        return [
            Layer("conv1", "bn0", 1, (("bn1", 0), ("bn2", 5))),
            Layer("conv2", "bn1", 1, (("bn2", 0),)),
            Layer("fc"),
        ]


def expected(model, indicator, ratio, unit, scope, ratio_of, feature_maps, seed=1):
    """Brute-force reference oracle selecting units one by one."""
    gen = torch.Generator().manual_seed(seed)
    lists = []
    for spec in model.filters():
        name = f"{spec.name}.weight"
        W = model.get_parameter(name).abs()
        weights = list(product(*map(range, W.shape)))
        if indicator == "scale":
            if spec.bn is None:
                continue
            gamma = model.get_parameter(f"{spec.bn}.weight").abs()
            units = [
                (gamma[s].item(), [w for w in weights if w[spec.bn_dim] == s])
                for s in range(W.shape[spec.bn_dim])
            ]
        else:
            named = {}
            for w in weights:
                named.setdefault(w[: {"channel": 1, "filter": 2, "weight": 4}[unit]], []).append(w)
            draw = torch.rand(len(named), generator=gen).tolist()
            units = [
                (W[tuple(zip(*unit_weights))].sum().item() if indicator == "l1" else r, unit_weights)
                for r, unit_weights in zip(draw, named.values())
            ]
        lists.append([(value, {(name, w) for w in unit_weights}) for value, unit_weights in units])

    extracted = set()
    for units in lists if scope == "layer" else [sum(lists, [])]:
        units = [unit_weights for _, unit_weights in sorted(units, key=lambda entry: -entry[0])]
        n = min(len(units), int(ratio * len(units) + 1e-6))
        if ratio_of == "weights":
            total_w = len(set().union(*units))
            limit = min(total_w, int(ratio * total_w + 1e-6))
            n = max(n for n in range(len(units) + 1) if len(set().union(*units[:n])) <= limit)
        extracted.update(*units[:n])

    if feature_maps == "removed":
        for spec in model.filters():
            W = model.get_parameter(f"{spec.name}.weight")
            targets = [(spec.name, 0), *spec.behind]
            if spec.bn is not None and spec.bn_dim == 0 and (spec.bn, 0) not in targets:
                targets.append((spec.bn, 0))
            for s in range(len(W)):
                if {(f"{spec.name}.weight", (s, *w)) for w in product(*map(range, W.shape[1:]))} <= extracted:
                    for mod_name, offset in targets:
                        for suffix in ("weight", "bias"):
                            pname = f"{mod_name}.{suffix}"
                            if pname in dict(model.named_parameters()) and pname != f"{spec.name}.weight":
                                extracted.add((pname, (offset + s,)))
    return extracted


def _valid_option_cases():
    cases = []
    for scope, ratio_of, feature_maps in product(("global", "layer"), ("weights", "units"), ("kept", "removed")):
        cases.append(("scale", None, scope, ratio_of, feature_maps))
        for indicator, unit in product(("l1", "random"), ("filter", "channel", "weight")):
            cases.append((indicator, unit, scope, ratio_of, feature_maps))
    return cases


@pytest.mark.parametrize(
    "indicator,unit,scope,ratio_of,feature_maps",
    _valid_option_cases(),
    ids=lambda x: str(x),
)
def test_extract(indicator, unit, scope, ratio_of, feature_maps):
    """Highest-ranked units are zeroed, remaining parameters stay intact, and restore recovers f* exactly."""
    torch.manual_seed(0)
    model = Small()
    f_star = {name: p.detach().clone() for name, p in model.named_parameters()}
    extracted = expected(model, indicator, RATIO, unit, scope, ratio_of, feature_maps, seed=1)

    kwargs = dict(scope=scope, ratio_of=ratio_of, feature_maps=feature_maps)
    if indicator != "scale":
        kwargs["unit"] = unit
        kwargs["generator"] = torch.Generator().manual_seed(1)
    key = extract(model, indicator, RATIO, **kwargs)

    zero = {(name, tuple(w)) for name, p in model.named_parameters() for w in (p == 0).nonzero().tolist()}
    assert zero == extracted
    assert all(torch.equal(p, f_star[name].where(p != 0, 0)) for name, p in model.named_parameters())
    restore(model, key)
    assert all(torch.equal(p, f_star[name]) for name, p in model.named_parameters())


@pytest.mark.parametrize("ratio", [0.0, 1.0])
@pytest.mark.parametrize("indicator", ["l1", "scale", "random"])
@pytest.mark.parametrize("ratio_of", ["weights", "units"])
@pytest.mark.parametrize("scope", ["global", "layer"])
def test_ratio_boundaries(ratio, indicator, ratio_of, scope):
    torch.manual_seed(0)
    model = Small()
    f_star = {name: p.detach().clone() for name, p in model.named_parameters()}
    kwargs = dict(scope=scope, ratio_of=ratio_of)
    if indicator == "random":
        kwargs["generator"] = torch.Generator().manual_seed(7)
    key = extract(model, indicator, ratio, **kwargs)

    if ratio == 0.0:
        assert key == {}
        assert all(torch.equal(p, f_star[name]) for name, p in model.named_parameters())
    else:
        for spec in model.filters():
            if indicator == "scale" and spec.bn is None:
                assert torch.equal(model.get_parameter(f"{spec.name}.weight"), f_star[f"{spec.name}.weight"])
            else:
                assert (model.get_parameter(f"{spec.name}.weight") == 0).all()
    restore(model, key)
    assert all(torch.equal(p, f_star[name]) for name, p in model.named_parameters())


def test_rounding_precision():
    """Float representation error in ratio * D (e.g. 0.29 * 100 == 28.999999999999996) must not under-extract."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 10, bias=False), nn.Linear(10, 10, bias=False), nn.Linear(10, 2, bias=False))
    key = extract(model, "l1", 0.29, unit="weight")
    assert len(key["1.weight"][0]) == 29
    restore(model, key)


def test_auto_discovery_and_explicit_layers():
    """Conv/Linear models work without filters() for l1/random, and via layers= for scale."""
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.Conv2d(8, 12, 3, padding=1),
        nn.BatchNorm2d(12),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(12, 4),
    )
    f_star = {name: p.detach().clone() for name, p in model.named_parameters()}

    assert [s.name for s in resolve_layers(model)] == ["3"]
    key_l1 = extract(model, "l1", 0.2)
    assert set(key_l1) == {"3.weight"}
    assert torch.equal(model[0].weight, f_star["0.weight"])
    assert torch.equal(model[8].weight, f_star["8.weight"])
    restore(model, key_l1)
    assert all(torch.equal(p, f_star[name]) for name, p in model.named_parameters())

    with pytest.raises(ValueError, match="normalization"):
        extract(model, "scale", 0.2)

    nn.init.uniform_(model[4].weight, 0.5, 2.0)
    key_scale = extract(model, "scale", 0.25, layers=[("3", "4")], feature_maps="removed")
    assert "3.weight" in key_scale
    assert "4.weight" in key_scale and "4.bias" in key_scale and "3.bias" in key_scale
    restore(model, key_scale)
    assert torch.equal(model[3].weight, f_star["3.weight"])


def test_invalid_options_and_edge_cases():
    model = Small()
    with pytest.raises(ValueError, match="indicator"):
        extract(model, "invalid", 0.1)
    with pytest.raises(ValueError, match="unit"):
        extract(model, "l1", 0.1, unit="bad")
    with pytest.raises(ValueError, match="scale"):
        extract(model, "scale", 0.1, unit="filter")
    with pytest.raises(ValueError, match="scope"):
        extract(model, "l1", 0.1, scope="bad")
    with pytest.raises(ValueError, match="ratio_of"):
        extract(model, "l1", 0.1, ratio_of="bad")
    with pytest.raises(ValueError, match="feature_maps"):
        extract(model, "l1", 0.1, feature_maps="bad")
    for bad_ratio in (-0.1, 1.1, float("nan"), True, torch.tensor(True), torch.tensor([0.1])):
        with pytest.raises(ValueError, match="ratio"):
            extract(model, "l1", bad_ratio)
    with pytest.raises(ValueError, match="duplicate"):
        extract(model, "l1", 0.1, layers=["conv1", "conv1"])
    with pytest.raises(ValueError, match="bn_dim"):
        extract(model, "scale", 0.1, layers=[("conv1", "bn0", 2)])
    with pytest.raises(ValueError, match="channels"):
        extract(model, "scale", 0.1, layers=[("conv1", "bn0", 0)])
    with pytest.raises(ValueError, match="behind"):
        extract(model, "l1", 0.1, layers=[Layer("conv1", "bn0", 1, (("bn1", 2),))])
    with pytest.raises(ValueError, match="behind offset"):
        extract(model, "l1", 0.1, layers=[Layer("conv1", "bn0", 1, (("bn1", -1),))])

    for scalar_ratio in (np.float32(0.2), torch.tensor(0.2)):
        k_scalar = extract(model, "l1", scalar_ratio)
        assert k_scalar
        restore(model, k_scalar)

    class AttrFilters(nn.Module):
        def __init__(self, attr):
            super().__init__()
            self.filters = attr
            self.l1, self.l2, self.l3 = nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 2)

    for attr in (64, nn.ModuleList([nn.Linear(2, 2)])):
        m_attr = AttrFilters(attr)
        k_attr = extract(m_attr, "l1", 0.25)
        assert k_attr
        restore(m_attr, k_attr)

    small_bn = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.Conv2d(8, 12, 3, padding=1),
        nn.BatchNorm2d(12),
        nn.Conv2d(12, 4, 3, padding=1),
    )
    with pytest.warns(UserWarning, match="empty key"):
        empty_key = extract(small_bn, "scale", 0.05, layers=[("1", "2")])
    assert empty_key == {}

    with pytest.raises(ValueError, match="trials"):
        evaluate(Small(), [], torch.device("cpu"), trials=0)

    no_affine = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4, affine=False), nn.Conv2d(4, 5, 3))
    with pytest.raises(ValueError, match="gamma"):
        extract(no_affine, "scale", 0.2, layers=[("0", "1")])

    shallow = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    with pytest.raises(ValueError, match="at least 3"):
        extract(shallow, "l1", 0.2)

    grad_model = Small()
    removed = {name: torch.zeros_like(p, dtype=torch.bool) for name, p in grad_model.named_parameters()}
    removed["conv1.weight"][0, 0, 0, 0] = True
    k = zero_out(grad_model, removed)
    assert grad_model.conv1.weight[0, 0, 0, 0].item() == 0.0
    restore(grad_model, k)


def test_channels_last_serialization_and_dtype_restore(tmp_path):
    """Extraction and restoration work on channels_last tensors and survive torch.save/load and dtype casts."""
    torch.manual_seed(0)
    base = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1, bias=False),
        nn.Conv2d(8, 12, 3, padding=1, bias=False),
        nn.Conv2d(12, 4, 3, padding=1, bias=False),
    )
    cl_model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1, bias=False),
        nn.Conv2d(8, 12, 3, padding=1, bias=False),
        nn.Conv2d(12, 4, 3, padding=1, bias=False),
    )
    cl_model.load_state_dict(base.state_dict())
    cl_model = cl_model.to(memory_format=torch.channels_last)
    assert not cl_model[1].weight.is_contiguous()

    orig_w = base[1].weight.detach().clone()
    key_cl = extract(cl_model, "l1", 0.25)
    key_base = extract(base, "l1", 0.25)
    assert torch.equal(key_cl["1.weight"][0], key_base["1.weight"][0])
    assert torch.equal(key_cl["1.weight"][1], key_base["1.weight"][1])
    assert torch.equal(cl_model[1].weight, base[1].weight)

    key_path = tmp_path / "access_key.pt"
    torch.save(key_cl, key_path)
    loaded_key = torch.load(key_path, map_location="cpu", weights_only=True)

    restore(cl_model, loaded_key)
    assert torch.equal(cl_model[1].weight, orig_w)

    double_base = base.to(dtype=torch.float64)
    restore(double_base, loaded_key)
    assert torch.equal(double_base[1].weight, orig_w.to(dtype=torch.float64))


def test_random_generator_isolation():
    """Passing a Generator yields reproducible keys without advancing global RNG."""
    torch.manual_seed(0)
    m1, m2 = Small(), Small()
    m2.load_state_dict(m1.state_dict())

    state_before = torch.get_rng_state()
    k1 = extract(m1, "random", 0.2, generator=torch.Generator().manual_seed(42))
    assert torch.equal(state_before, torch.get_rng_state())
    k2 = extract(m2, "random", 0.2, generator=torch.Generator().manual_seed(42))
    assert set(k1) == set(k2)
    for name in k1:
        assert torch.equal(k1[name][0], k2[name][0])


@pytest.mark.parametrize("name", NETWORKS)
def test_filters(name):
    """filters() lists every hidden convolution with exact adjacent and downstream BN channel wiring."""
    model = NETWORKS[name](3, 10).eval()
    number, read = {}, {}

    def forward(layer, x, y):
        read[layer] = x[0][0, :, 0, 0]
        return number[layer].view(1, -1, 1, 1).expand_as(y)

    names = {n: layer for n, layer in model.named_modules() if isinstance(layer, (nn.Conv2d, nn.BatchNorm2d))}
    for layer in names.values():
        start = 1 + sum(map(len, number.values()))
        number[layer] = torch.arange(start, start + len(layer.weight)).float()
        layer.register_forward_hook(forward)
    model(torch.zeros(1, 3, 32, 32))

    convs = [layer for layer in names.values() if isinstance(layer, nn.Conv2d)]
    listed = [
        (names[spec.name], [(names[bn], offset) for bn, offset in spec.behind], names[spec.bn], spec.bn_dim)
        for spec in model.filters()
    ]
    assert {conv for conv, _, _, _ in listed} == {conv for conv in convs if read[conv].any()}
    for conv, behind, own, dim in listed:
        assert all(torch.equal(read[bn][offset : offset + len(number[conv])], number[conv]) for bn, offset in behind)
        assert torch.equal(read[own], number[conv]) if dim == 0 else torch.equal(read[conv], number[own])
    hidden = torch.cat([number[conv] for conv, _, _, _ in listed])
    channels = sum(torch.isin(read[layer], hidden).sum() for layer in names.values() if layer not in convs)
    assert channels == sum(len(number[conv]) * len(behind) for conv, behind, _, _ in listed)


@pytest.mark.parametrize("name", NETWORKS)
@pytest.mark.parametrize("indicator", ["l1", "scale", "random"])
def test_end_to_end_networks(name, indicator):
    """End-to-end check on built-in networks: key <= 5%, input/output untouched, bit-identical logit restoration."""
    torch.manual_seed(0)
    model = NETWORKS[name](3, 10).eval()
    for mod in model.modules():
        if isinstance(mod, nn.BatchNorm2d):
            nn.init.uniform_(mod.weight, 0.1, 2.0)

    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        logits_before = model(x).clone()

    input_param_name = {"VGG-19": "conv.0.weight", "ResNet-164": "conv.weight", "DenseNet-40": "conv.0.weight"}[name]
    output_param_name = {"VGG-19": "fc.2.weight", "ResNet-164": "fc.weight", "DenseNet-40": "fc.weight"}[name]
    input_before = model.get_parameter(input_param_name).detach().clone()
    output_before = model.get_parameter(output_param_name).detach().clone()

    kwargs = {"generator": torch.Generator().manual_seed(0)} if indicator == "random" else {}
    key = extract(model, indicator, 0.05, **kwargs)

    total_params = sum(p.numel() for p in model.parameters())
    listed_weights = sum(model.get_parameter(f"{spec.name}.weight").numel() for spec in model.filters())
    key_elems = sum(len(pos) for pos, _ in key.values())
    assert 0 < key_elems <= 0.05 * listed_weights + 1e-6
    assert key_elems <= 0.05 * total_params + 1e-6
    assert torch.equal(model.get_parameter(input_param_name), input_before)
    assert torch.equal(model.get_parameter(output_param_name), output_before)

    restore(model, key)
    with torch.no_grad():
        logits_after = model(x)
    assert torch.equal(logits_before, logits_after)


def test_vgg_include_hidden_fc_via_layers():
    """VGG-19 hidden FC layers can be included via layers=."""
    torch.manual_seed(0)
    model = NETWORKS["VGG-19"](3, 10).eval()
    f_star = {name: p.detach().clone() for name, p in model.named_parameters()}
    key = extract(model, "l1", 0.05, layers=[*model.filters(), "fc.0", "fc.1"], unit="channel", scope="layer")
    assert "fc.0.weight" in key and "fc.1.weight" in key
    assert "conv.0.weight" not in key and "fc.2.weight" not in key
    restore(model, key)
    assert all(torch.equal(p, f_star[name]) for name, p in model.named_parameters())


def test_accuracy_sample_weighted():
    """accuracy() must weight by sample count, not average batch means."""
    class ConstantModel(nn.Module):
        def forward(self, x):
            return torch.tensor([[1.0, 0.0]]).expand(len(x), -1)

    loader = [
        (torch.zeros(4, 2), torch.zeros(4, dtype=torch.long)),
        (torch.zeros(1, 2), torch.ones(1, dtype=torch.long)),
    ]
    assert accuracy(ConstantModel(), loader, torch.device("cpu")) == pytest.approx(80.0)


def test_callable_indicator():
    torch.manual_seed(0)
    model = Small()
    f_star = {name: p.detach().clone() for name, p in model.named_parameters()}

    for unit in ("filter", "channel", "weight"):
        k_builtin = extract(model, "l1", 0.25, unit=unit)
        restore(model, k_builtin)
        k_custom = extract(model, lambda w: w.abs(), 0.25, unit=unit)
        restore(model, k_custom)
        assert set(k_builtin) == set(k_custom)
        for pname in k_builtin:
            assert torch.equal(k_builtin[pname][0], k_custom[pname][0])

    k_pos = extract(model, lambda w: w, 0.2, unit="weight")
    assert all((vals > 0).all() for _, vals in k_pos.values())
    restore(model, k_pos)
    k_neg = extract(model, lambda w: -w, 0.2, unit="weight")
    assert all((vals < 0).all() for _, vals in k_neg.values())
    restore(model, k_neg)

    mean_l1 = lambda w: w.abs().mean(dim=tuple(range(2, w.ndim)), keepdim=True) if w.ndim > 2 else w.abs()
    k_mean = extract(model, mean_l1, 0.25)
    assert k_mean
    restore(model, k_mean)

    k_ch = extract(model, lambda w: w.flatten(1).norm(p=2, dim=1), 0.3)
    assert k_ch
    restore(model, k_ch)
    with pytest.raises(ValueError, match="coarser"):
        extract(model, lambda w: w.flatten(1).norm(p=2, dim=1), 0.3, unit="weight")

    k_inplace = extract(model, lambda w: w.abs_(), 0.2, unit="weight")
    restore(model, k_inplace)
    assert all(torch.equal(p, f_star[name]) for name, p in model.named_parameters())

    with pytest.raises(ValueError, match="torch.Tensor"):
        extract(model, lambda w: 1.0, 0.2)
    with pytest.raises(ValueError, match="incompatible"):
        extract(model, lambda w: torch.ones(2, 2), 0.2)
    with pytest.raises(ValueError, match="non-finite"):
        extract(model, lambda w: torch.full_like(w, float("nan")), 0.2)
    with pytest.raises(ValueError, match="non-finite"):
        extract(model, lambda w: torch.full_like(w, float("inf")), 0.2)
    assert all(torch.equal(p, f_star[name]) for name, p in model.named_parameters())


def test_direct_parameter_names_transformer_and_lstm():
    torch.manual_seed(0)

    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(8)
            self.attn = nn.MultiheadAttention(8, 2, batch_first=True)
            self.rnn = nn.LSTM(8, 8, batch_first=True)
            nn.init.uniform_(self.norm.weight, 0.2, 2.0)

        def forward(self, x):
            y, _ = self.attn(self.norm(x), self.norm(x), self.norm(x))
            out, _ = self.rnn(y)
            return out

    model = TinyBlock().eval()
    x = torch.randn(2, 4, 8)
    with torch.no_grad():
        out_before = model(x).clone()

    key_l1 = extract(model, "l1", 0.2, layers=["attn.in_proj_weight", "rnn.weight_ih_l0", "rnn.weight_hh_l0"])
    assert set(key_l1) <= {"attn.in_proj_weight", "rnn.weight_ih_l0", "rnn.weight_hh_l0"} and key_l1
    restore(model, key_l1)
    with torch.no_grad():
        assert torch.equal(model(x), out_before)

    key_scale = extract(model, "scale", 0.25, layers=[Layer("attn.in_proj_weight", "norm", 1)])
    assert "attn.in_proj_weight" in key_scale
    restore(model, key_scale)
    with torch.no_grad():
        assert torch.equal(model(x), out_before)


def test_predicate_layers_and_duplicate_param_detection():
    torch.manual_seed(0)
    model = Small()
    specs = resolve_layers(model, lambda name, mod: isinstance(mod, nn.Conv2d))
    assert [s.name for s in specs] == ["conv1", "conv2"]

    key = extract(model, "l1", 0.2, layers=lambda name, mod: isinstance(mod, nn.Conv2d))
    assert "fc.weight" not in key and key
    restore(model, key)

    with pytest.raises(ValueError, match="duplicate"):
        extract(model, "l1", 0.1, layers=["conv1", "conv1.weight"])
    with pytest.raises(ValueError, match="iterable"):
        extract(model, "l1", 0.1, layers="conv1")
    with pytest.raises(ValueError, match="iterable"):
        extract(model, "l1", 0.1, layers=Layer("conv1"))
    with pytest.raises(ValueError, match="bound filters method"):
        extract(model, "l1", 0.1, layers=model.filters)


def test_bn_offset_sliced_norm_and_densenet_downstream():
    torch.manual_seed(0)
    model = Small()
    f_star = {name: p.detach().clone() for name, p in model.named_parameters()}

    specs = [
        Layer("conv1", "bn2", 0, bn_offset=5),
        Layer("conv2", "bn2", 0, bn_offset=0),
    ]
    key = extract(model, "scale", 0.3, layers=specs, feature_maps="removed")
    assert "bn2.weight" in key and "bn2.bias" in key
    restore(model, key)
    assert all(torch.equal(p, f_star[name]) for name, p in model.named_parameters())

    dnet = NETWORKS["DenseNet-40"](3, 10).eval()
    for mod in dnet.modules():
        if isinstance(mod, nn.BatchNorm2d):
            nn.init.uniform_(mod.weight, 0.1, 2.0)
    downstream_specs = [
        Layer(f"conv.{m}", f"bn.{m}", 0, bn_offset=0 if m in (13, 26) else dnet.conv[m].in_channels)
        for m in range(1, 39)
    ]
    k_dnet = extract(dnet, "scale", 0.05, layers=downstream_specs)
    total_params = sum(p.numel() for p in dnet.parameters())
    assert 0 < sum(len(pos) for pos, _ in k_dnet.values()) <= 0.05 * total_params + 1e-6
    restore(dnet, k_dnet)

    for ind in ("scale", "l1"):
        with pytest.raises(ValueError, match="bn_offset"):
            extract(model, ind, 0.2, layers=[Layer("conv1", "bn2", 0)], feature_maps="removed")
        with pytest.raises(ValueError, match="bn_offset"):
            extract(model, ind, 0.2, layers=[Layer("conv1", "bn2", 0, bn_offset=-1)], feature_maps="removed")
        with pytest.raises(ValueError, match="bn_offset"):
            extract(model, ind, 0.2, layers=[Layer("conv1", "bn2", 0, bn_offset=6)], feature_maps="removed")
        with pytest.raises(ValueError, match="unknown normalization"):
            extract(model, ind, 0.2, layers=[Layer("conv1", "missing_bn", 0)], feature_maps="removed")


def test_behind_dim1_downstream_filter_zeroing():
    torch.manual_seed(0)
    model = Small()
    f_star = {name: p.detach().clone() for name, p in model.named_parameters()}

    spec = Layer("conv1", "bn1", 0, behind=(("bn1", 0, 0), ("conv2", 0, 1)))
    key = extract(model, "scale", 0.25, layers=[spec], feature_maps="removed")
    zeroed_ch = (model.conv1.weight.flatten(1) == 0).all(1)
    assert zeroed_ch.sum().item() == 1
    assert (model.conv2.weight[:, zeroed_ch] == 0).all()
    assert (model.conv2.weight[:, ~zeroed_ch] != 0).all()
    assert "conv2.weight" in key

    restore(model, key)
    assert all(torch.equal(p, f_star[name]) for name, p in model.named_parameters())

    direct_spec = Layer("conv1", behind=(("bn1.bias", 0, 0),))
    k_dir = extract(model, "l1", 0.25, layers=[direct_spec], unit="channel", feature_maps="removed")
    assert "bn1.bias" in k_dir and "bn1.weight" not in k_dir
    restore(model, k_dir)
    assert all(torch.equal(p, f_star[name]) for name, p in model.named_parameters())

    with pytest.raises(ValueError, match="behind dim"):
        extract(model, "l1", 0.2, layers=[Layer("conv1", behind=(("conv2", 0, 2),))])
    with pytest.raises(ValueError, match="exceeds shape"):
        extract(model, "l1", 0.2, layers=[Layer("conv1", behind=(("conv2", 1, 1),))])
    with pytest.raises(ValueError, match="matched no parameter"):
        extract(model, "l1", 0.2, layers=[Layer("conv1", behind=(("nonexistent", 0),))])


def test_stable_tie_breaking():
    model = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False), nn.Linear(4, 2, bias=False))
    with torch.no_grad():
        model[1].weight.fill_(1.0)
    key = extract(model, "l1", 0.25, unit="weight")
    assert torch.equal(key["1.weight"][0], torch.tensor([12, 13, 14, 15]))
    restore(model, key)

