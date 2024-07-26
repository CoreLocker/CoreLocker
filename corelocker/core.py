"""Access key extraction and restoration."""
import numbers
from typing import NamedTuple
import warnings

import torch
import torch.nn as nn

_AUTO_LAYER_TYPES = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear)


class Layer(NamedTuple):
    """Specification of an extractable layer or weight parameter.

    name       Module path in ``model.named_modules()`` (for example ``"conv.1"``) or direct parameter path in
               ``model.named_parameters()`` (for example ``"attn.in_proj_weight"`` or ``"lstm.weight_ih_l0"``).
    bn         Adjacent normalization layer path (BatchNorm, LayerNorm, GroupNorm, etc.) whose 1-D scaling weights
               |gamma| score this layer under ``indicator="scale"``.
    bn_dim     Dimension scaled by ``bn``: ``0`` for output channels or ``1`` for input channels.
    behind     Downstream ``(name, offset)`` or ``(name, offset, dim)`` entries used when ``feature_maps="removed"``.
               ``dim=0`` (default) zeroes bias/normalization parameters along dim 0; ``dim=1`` zeroes linked
               input-channel weights in a subsequent layer.
    bn_offset  Optional channel offset into ``bn.weight`` for concatenated normalization layers. ``None`` requires an
               exact length match; an integer slices ``bn.weight[bn_offset : bn_offset + channels]``.
    """

    name: str
    bn: str | None = None
    bn_dim: int = 0
    behind: tuple = ()
    bn_offset: int | None = None


def weight_param_name(named_params, name):
    """Resolve a module path or direct parameter name to a key in ``named_params``."""
    if name in named_params:
        return name
    candidate = f"{name}.weight"
    if candidate in named_params:
        return candidate
    raise ValueError(f"layer {name!r} has no weight parameter")


def resolve_layers(model, layers=None):
    """Resolve and validate the extractable layers for ``model``.

    ``layers`` may be:
    - ``None``: uses ``model.filters()`` if callable, otherwise all Conv/Linear modules in registration order excluding
      the first (input) and last (output) layers;
    - a callable predicate ``fn(name, module) -> bool`` applied over ``model.named_modules()``;
    - an iterable of layer/parameter names, tuples, or ``Layer`` specs.
    """
    if layers is None:
        filters_fn = getattr(model, "filters", None)
        if callable(filters_fn) and not isinstance(filters_fn, nn.Module):
            raw = filters_fn()
        else:
            found = [name for name, mod in model.named_modules() if isinstance(mod, _AUTO_LAYER_TYPES)]
            if len(found) < 3:
                raise ValueError(
                    "auto-discovery requires at least 3 Conv/Linear layers to leave input and output layers untouched; "
                    "pass layers= explicitly"
                )
            raw = found[1:-1]
    elif callable(layers):
        if layers == getattr(model, "filters", None):
            raise ValueError("pass layers=None or layers=model.filters(), not the bound filters method")
        raw = [name for name, mod in model.named_modules() if layers(name, mod)]
    elif isinstance(layers, (str, Layer)):
        raise ValueError("layers must be an iterable of layer specs or a callable, not a single str or Layer")
    else:
        raw = layers

    named_modules = dict(model.named_modules())
    named_params = dict(model.named_parameters())
    specs = []
    seen = set()
    for item in raw:
        spec = item if isinstance(item, Layer) else Layer(item) if isinstance(item, str) else Layer(*item)
        if spec.bn_dim not in (0, 1):
            raise ValueError(f"invalid bn_dim={spec.bn_dim!r} for layer {spec.name!r}; expected 0 or 1")
        if spec.bn_offset is not None and (
            isinstance(spec.bn_offset, bool) or not isinstance(spec.bn_offset, int) or spec.bn_offset < 0
        ):
            raise ValueError(f"invalid bn_offset={spec.bn_offset!r} for layer {spec.name!r}; expected non-negative int")
        pname = weight_param_name(named_params, spec.name)
        if pname in seen:
            raise ValueError(f"duplicate layer {spec.name!r}")
        weight = named_params[pname]
        if weight.ndim < 2:
            raise ValueError(f"layer {spec.name!r} weight must have at least 2 dimensions, got {weight.ndim}")
        if spec.bn is not None:
            if spec.bn not in named_modules:
                raise ValueError(f"unknown normalization layer {spec.bn!r} for layer {spec.name!r}")
            channels = weight.shape[spec.bn_dim]
            for suffix in ("weight", "bias"):
                bn_pname = f"{spec.bn}.{suffix}"
                if bn_pname in named_params:
                    p = named_params[bn_pname]
                    if p.ndim != 1:
                        raise ValueError(
                            f"normalization parameter {bn_pname!r} must be 1-D, got shape {tuple(p.shape)}"
                        )
                    if spec.bn_offset is None:
                        if len(p) != channels:
                            raise ValueError(
                                f"normalization layer {spec.bn!r} has {len(p)} channels, but layer {spec.name!r} "
                                f"dim {spec.bn_dim} has size {channels} (pass bn_offset= to slice)"
                            )
                    elif spec.bn_offset + channels > len(p):
                        raise ValueError(
                            f"bn_offset slice [{spec.bn_offset}:{spec.bn_offset + channels}] exceeds {len(p)} "
                            f"channels of {bn_pname!r} for layer {spec.name!r}"
                        )
        for entry in spec.behind:
            if len(entry) == 2:
                target_name, offset = entry
                dim = 0
            elif len(entry) == 3:
                target_name, offset, dim = entry
            else:
                raise ValueError(
                    f"invalid behind entry {entry!r} for layer {spec.name!r}; expected (name, offset[, dim])"
                )
            if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
                raise ValueError(f"invalid behind offset {offset!r} for ({spec.name!r}, {target_name!r})")
            if dim not in (0, 1):
                raise ValueError(f"invalid behind dim {dim!r} for ({spec.name!r}, {target_name!r}); expected 0 or 1")
            if dim == 0:
                check_names = (
                    [target_name]
                    if target_name in named_params
                    else [p for p in (f"{target_name}.weight", f"{target_name}.bias") if p in named_params]
                )
            else:
                check_names = (
                    [target_name]
                    if target_name in named_params
                    else ([f"{target_name}.weight"] if f"{target_name}.weight" in named_params else [])
                )
            if not check_names:
                raise ValueError(f"behind target {target_name!r} for layer {spec.name!r} matched no parameter")
            for target_param in check_names:
                p = named_params[target_param]
                if dim >= p.ndim or offset + weight.shape[0] > p.shape[dim]:
                    raise ValueError(
                        f"behind slice [{offset}:{offset + weight.shape[0]}] on dim {dim} exceeds shape "
                        f"{tuple(p.shape)} of {target_param!r} for layer {spec.name!r}"
                    )
        seen.add(pname)
        specs.append(spec)
    return specs


@torch.no_grad()
def extract(
    model,
    indicator="l1",
    ratio=0.05,
    *,
    layers=None,
    unit=None,
    scope="global",
    ratio_of="weights",
    feature_maps="kept",
    generator=None,
):
    """Extract an access key by zeroing the highest-ranked units in place and returning their original values.

    Mutates ``model`` in place. Call ``restore(model, key)`` before running another extraction on the same model.

    indicator     ``"l1"``: sum of absolute weights of a unit. ``"scale"``: |gamma| of the adjacent normalization
                  layer, representing all filters of its channel. ``"random"``: uniform random baseline. Or a callable
                  ``fn(weight) -> scores`` returning elementwise or unit-broadcastable importance scores.
    ratio         Extraction ratio in ``[0, 1]``.
    layers        Optional sequence of layer/parameter names, tuples, or ``Layer`` specs, or a callable predicate
                  ``fn(name, module) -> bool``. Defaults to ``model.filters()`` if callable, or all Conv/Linear layers
                  except the first and last in registration order.
    unit          Extraction unit for ``"l1"``, ``"random"``, and callable indicators (defaults to ``"filter"`` for
                  elementwise scores; must be ``None`` for ``"scale"``): ``"filter"`` (q x q kernel in Conv, or single
                  weight in Linear), ``"channel"`` (all filters of one output channel / neuron), or ``"weight"``
                  (individual scalar weight).
    scope         ``"global"``: single ranking across all listed layers. ``"layer"``: separate ranking per layer.
    ratio_of      ``"weights"``: largest prefix of units holding at most ``ratio`` of listed weights.
                  ``"units"``: ``ratio`` of the listed units.
    feature_maps  ``"kept"``: zero weights only. ``"removed"``: when an output channel loses all its filters, also
                  zero its bias, downstream normalization gamma/beta, and any ``dim=1`` downstream weights in
                  ``behind``.
    generator     Optional ``torch.Generator`` for reproducible ``"random"`` extraction.
    """
    is_custom = callable(indicator)
    if not is_custom and indicator not in ("l1", "scale", "random"):
        raise ValueError(f"invalid indicator={indicator!r}; expected one of: l1, scale, random, or a callable")
    for opt_name, option, allowed in (
        ("scope", scope, ("global", "layer")),
        ("ratio_of", ratio_of, ("weights", "units")),
        ("feature_maps", feature_maps, ("kept", "removed")),
    ):
        if option not in allowed:
            raise ValueError(f"invalid {opt_name}={option!r}; expected one of: {', '.join(allowed)}")
    if isinstance(ratio, torch.Tensor) and ratio.ndim == 0 and ratio.dtype is not torch.bool:
        ratio = ratio.item()
    if isinstance(ratio, bool) or not isinstance(ratio, numbers.Real) or not 0 <= float(ratio) <= 1:
        raise ValueError(f"invalid ratio={ratio!r}; expected a number between 0 and 1")
    ratio = float(ratio)
    if indicator == "scale":
        if unit is not None:
            raise ValueError("unit cannot be set when indicator='scale' (scale always selects normalization channels)")
    elif is_custom:
        if unit is not None and unit not in ("filter", "channel", "weight"):
            raise ValueError(f"invalid unit={unit!r}; expected one of: filter, channel, weight")
    else:
        unit = "filter" if unit is None else unit
        if unit not in ("filter", "channel", "weight"):
            raise ValueError(f"invalid unit={unit!r}; expected one of: filter, channel, weight")

    specs = resolve_layers(model, layers)
    if not specs:
        raise ValueError("no extractable layers specified")

    named_params = dict(model.named_parameters())
    listed = list(entries(model, specs, indicator, unit, generator, named_params))
    if not listed:
        raise ValueError(
            "indicator='scale' requires at least one layer paired with a normalization layer; "
            "pass layers=[(layer, norm), ...] or implement model.filters()"
        )

    lists = [listed] if scope == "global" else [[entry] for entry in listed]
    removed = {name: torch.zeros_like(p, dtype=torch.bool) for name, p in named_params.items()}
    for units in lists:
        for name, mask in indicator_set(model, units, ratio, ratio_of).items():
            removed[name] |= mask

    if feature_maps == "removed":
        for spec in specs:
            wname = weight_param_name(named_params, spec.name)
            empty = removed[wname].flatten(1).all(1)
            if empty.any():
                targets = [(spec.name, 0, 0)]
                for entry in spec.behind:
                    targets.append((entry[0], entry[1], 0) if len(entry) == 2 else entry)
                if spec.bn is not None and spec.bn_dim == 0:
                    bn_target = (spec.bn, spec.bn_offset or 0, 0)
                    if bn_target not in targets:
                        targets.append(bn_target)
                for mod_name, offset, dim in targets:
                    if dim == 0:
                        param_names = (
                            (mod_name,)
                            if mod_name in removed
                            else (f"{mod_name}.weight", f"{mod_name}.bias")
                        )
                        for param_name in param_names:
                            if param_name in removed and param_name != wname:
                                removed[param_name][offset : offset + len(empty)][empty] = True
                    else:
                        param_name = mod_name if mod_name in removed else f"{mod_name}.weight"
                        if param_name in removed:
                            removed[param_name][:, offset : offset + len(empty)][:, empty] = True

    key = zero_out(model, removed)
    if ratio > 0 and not key:
        warnings.warn(
            f"extract(..., ratio={ratio}) returned an empty key because no unit fits within the budget",
            UserWarning,
            stacklevel=2,
        )
    return key


def _callable_scores(score, W_raw, W, unit):
    """Normalize the tensor returned by a callable indicator to a 3-D broadcast shape matching ``W``."""
    if not isinstance(score, torch.Tensor):
        raise ValueError(f"callable indicator must return a torch.Tensor, got {type(score).__name__}")
    score = score.to(W.device)
    if not torch.isfinite(score).all():
        raise ValueError("callable indicator returned non-finite (NaN or Inf) scores")
    if score.shape == W_raw.shape:
        s3 = score.reshape(W.shape)
    elif (
        score.ndim == W_raw.ndim
        and all(d == 1 for d in score.shape[2:])
        and score.shape[0] in (1, W.shape[0])
        and score.shape[1] in (1, W.shape[1])
    ):
        s3 = score.reshape(score.shape[0], score.shape[1], 1)
    elif score.ndim == 3 and all(a in (1, b) for a, b in zip(score.shape, W.shape)):
        s3 = score
    elif score.ndim == 1 and score.shape[0] == W.shape[0]:
        s3 = score.reshape(W.shape[0], 1, 1)
    else:
        raise ValueError(
            f"callable indicator returned shape {tuple(score.shape)}, incompatible with weight shape {tuple(W_raw.shape)}"
        )
    if unit is None:
        return s3.sum_to_size((*W.shape[:2], 1)) if s3.shape == W.shape else s3
    size = {"filter": (*W.shape[:2], 1), "channel": (W.shape[0], 1, 1), "weight": W.shape}[unit]
    if any(a < b for a, b in zip(s3.shape, size)):
        raise ValueError(
            f"callable indicator returned shape {tuple(score.shape)}, which is coarser than unit={unit!r}"
        )
    return s3.sum_to_size(size)


def entries(model, specs, indicator, unit, generator=None, named_params=None):
    """Yield ``(weight_param_name, indicator_tensor)`` pairs. Indicator tensors broadcast to the 3-D weight matrix
    shape ``(c_out, c_in, k)`` with size 1 along dimensions spanned by a unit."""
    if named_params is None:
        named_params = dict(model.named_parameters())
    is_custom = callable(indicator)
    for spec in specs:
        name = weight_param_name(named_params, spec.name)
        W_raw = named_params[name]
        W = matrix(model, name)
        if is_custom:
            yield name, _callable_scores(indicator(W_raw.detach().clone()), W_raw, W, unit)
        elif indicator != "scale":
            size = {"filter": (*W.shape[:2], 1), "channel": (W.shape[0], 1, 1), "weight": W.shape}[unit]
            if indicator == "l1":
                yield name, W.abs().sum_to_size(size)
            else:
                gen_device = generator.device if generator is not None else "cpu"
                yield name, torch.rand(size, device=gen_device, generator=generator).to(W.device)
        elif spec.bn is not None:
            try:
                gamma = model.get_parameter(f"{spec.bn}.weight")
            except AttributeError as exc:
                raise ValueError(f"normalization layer {spec.bn!r} has no affine weight parameter (gamma)") from exc
            channels = W.shape[spec.bn_dim]
            scale = gamma if spec.bn_offset is None else gamma[spec.bn_offset : spec.bn_offset + channels]
            yield name, scale.abs().unsqueeze(1 - spec.bn_dim).unsqueeze(2)


def indicator_set(model, listed, ratio, ratio_of):
    """Rank candidate units in ascending order of their indicator and return boolean extraction masks matching each
    parameter's shape."""
    rank = torch.cat([value.reshape(-1) for _, value in listed]).argsort(stable=True).argsort() + 1
    ranks = {name: torch.zeros_like(matrix(model, name), dtype=torch.long) for name, _ in listed}
    for (name, value), r in zip(listed, rank.split([value.numel() for _, value in listed])):
        ranks[name] = ranks[name].maximum(r.reshape_as(value))
    if ratio_of == "weights":
        rank = torch.cat([r.reshape(-1) for r in ranks.values()])
    D = len(rank)
    k = min(D, int(ratio * D + 1e-6))
    threshold = torch.cat([rank.new_zeros(1), rank.sort().values])[D - k] + 1
    return {name: (r >= threshold).reshape_as(model.get_parameter(name)) for name, r in ranks.items()}


def matrix(model, name):
    """Reshape a layer's weight parameter into logical shape ``(c_out, c_in, k)``."""
    W = model.get_parameter(name)
    return W.reshape(W.shape[0], W.shape[1], -1)


@torch.no_grad()
def zero_out(model, removed):
    """Zero out parameters marked in ``removed`` and return the access key mapping each parameter name to
    ``(flat_indices, original_values)`` in logical C-order."""
    key = {}
    for name, mask in removed.items():
        position = mask.reshape(-1).nonzero(as_tuple=False).squeeze(1)
        if len(position):
            weight = model.get_parameter(name)
            if weight.is_contiguous():
                flat = weight.view(-1)
                key[name] = (position, flat[position].detach().clone())
                flat[position] = 0
            else:
                coords = torch.unravel_index(position, weight.shape)
                key[name] = (position, weight[coords].detach().clone())
                weight[coords] = 0
    return key


@torch.no_grad()
def restore(model, key):
    """Write the extracted weights of an access key back into ``model`` in place."""
    for name, (position, value) in key.items():
        weight = model.get_parameter(name)
        pos = position.to(weight.device)
        val = value.to(device=weight.device, dtype=weight.dtype)
        if weight.is_contiguous():
            weight.view(-1)[pos] = val
        else:
            weight[torch.unravel_index(pos, weight.shape)] = val
