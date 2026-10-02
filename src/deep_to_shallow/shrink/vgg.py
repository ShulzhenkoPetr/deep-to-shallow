"""Shrinking VGG blocks.

VGG's features is a flat Sequential, so a linearized block is the run
``[conv, bn, Identity, conv]`` ending at index ``identity_i``. Those four
entries are replaced by a single trainable convolution, which shortens the
Sequential by three - hence the running index correction below.

The Reference-side activation each merged block is paired with (Eq. 3) is
derived from ``identity_i`` rather than restated in the config: for the
[conv, bn, act] layout it is the activation REMOVED_PER_MERGE positions past
the identity that named the block.
"""
from typing import Dict, List, Tuple

import torch
from torch import nn

from deep_to_shallow.analytical import fuse_conv_and_bn
from deep_to_shallow.modules import BlockWithAMap, DepthSeparableConv
from deep_to_shallow.shrink.base import (
    MergedBlock, as_list, check_linearized, merged_padding,
)
from deep_to_shallow.utils import freeze_model

REMOVED_PER_MERGE = 3  # four entries collapse into one


# How the merged convolution is initialised (config key ``init``). This used to
# be two booleans, init_mean and init_w_diff_nbr_channels, whose only legal
# combinations were the three below - and asking for 'mean' where the channel
# counts differed silently fell through to a random initialisation.
INIT_MODES = ('none', 'mean', 'mean_over_inputs')
DEFAULT_INIT = 'none'


def _mean_init(new_conv, layers, idx, device, mode: str, identity_i: int):
    """Initialises the replacement with the mean of the two convolutions it replaces.

    Averaging accelerates fine-tuning at kernel size 3x3 (paper subsection 4.1).

    ``mean`` adds the two kernels directly, which needs them to have the same
    shape. ``mean_over_inputs`` first collapses the second kernel over its input
    channels, which is what makes a merge across differing channel counts
    expressible at all.
    """
    conv_bn_prev = fuse_conv_and_bn(layers[idx - 2], layers[idx - 1], device)
    conv_next = layers[idx + 1]

    if mode == 'mean':
        if conv_bn_prev.weight.shape != conv_next.weight.shape:
            raise ValueError(
                f"init: 'mean' cannot initialise the merge at identity_i {identity_i}: the two "
                f"convolutions have shapes {tuple(conv_bn_prev.weight.shape)} and "
                f"{tuple(conv_next.weight.shape)}, which cannot be averaged directly "
                f"({conv_bn_prev.in_channels} -> {conv_bn_prev.out_channels} -> "
                f"{conv_next.out_channels} channels). Use init: 'mean_over_inputs', which "
                "collapses the second kernel over its input channels first.")
        next_weight = conv_next.weight
    else:
        next_weight = conv_next.weight.mean(dim=1, keepdim=True)

    mean_weight = (conv_bn_prev.weight + next_weight) / 2
    mean_bias = (conv_bn_prev.bias + conv_next.bias) / 2

    if mean_weight.shape != new_conv.weight.shape:
        raise ValueError(
            f"init: {mode!r} produced a {tuple(mean_weight.shape)} kernel for a "
            f"{tuple(new_conv.weight.shape)} replacement at identity_i {identity_i}; the "
            "merged convolution's shape is not reachable by averaging these two")

    with torch.no_grad():
        new_conv.weight.copy_(mean_weight)
        new_conv.bias.copy_(mean_bias)


def _init_mode(config) -> str:
    mode = getattr(config, 'init', DEFAULT_INIT)
    if mode not in INIT_MODES:
        raise ValueError(
            f"unknown init {mode!r}; expected one of {list(INIT_MODES)}")
    return mode


def _check_merge_site(layers, idx: int, identity_i: int) -> None:
    """Verifies features[idx] really is a linearized activation between two convs.

    The index arithmetic below is unforgiving: an identity_i that is off by one
    would merge across a live activation, or dissolve a convolution that should
    have been kept, with no visible symptom.
    """
    if not 2 <= idx < len(layers) - 1:
        raise ValueError(
            f"identity_i {identity_i} leaves no room for the [conv, bn, act, conv] run it "
            f"names (features has {len(layers)} entries at this point)")

    check_linearized(layers[idx], f'features[{identity_i}]')

    expected = {'before_conv': (idx - 2, nn.Conv2d), 'after_conv': (idx + 1, nn.Conv2d)}
    for role, (position, kind) in expected.items():
        if not isinstance(layers[position], kind):
            raise ValueError(
                f"identity_i {identity_i} does not name a mergeable block: expected a "
                f"{kind.__name__} at features[{position}] ({role}), found "
                f"{type(layers[position]).__name__}. features around it: "
                f"{[type(m).__name__ for m in layers[max(0, idx - 2):idx + 2]]}")


def _reference_probe_positions(reference_layers, identity_positions: List) -> List[int]:
    """Where to probe the Reference for the activation maps of Eq. 3.

    Eq. 3 pairs each Reference activation map with the Shrunk one at the same
    place. Pointing somewhere else trains happily while aligning unrelated
    feature maps, which is why these positions are derived from identity_i
    rather than being a config key to keep in sync by hand.

    For the [conv, bn, act] layout the activation following a merged block sits
    REMOVED_PER_MERGE positions past the identity that named the block.
    """
    positions = [i + REMOVED_PER_MERGE for i in identity_positions]

    for identity_i, reference_i in zip(identity_positions, positions):
        if not 0 <= reference_i < len(reference_layers):
            raise ValueError(
                f"identity_i {identity_i} implies a Reference activation at "
                f"features[{reference_i}], which is out of range for a Reference with "
                f"{len(reference_layers)} feature layers")
        probed = reference_layers[reference_i]
        if isinstance(probed, (nn.Conv2d, nn.BatchNorm2d)):
            raise ValueError(
                f"identity_i {identity_i} implies a Reference activation at "
                f"features[{reference_i}], but that is a {type(probed).__name__}; Eq. 3 "
                "would compare a pre-activation map against a post-activation one. The "
                "Reference does not have the [conv, bn, act] layout this assumes.")

    return positions


def build_vgg(reference: nn.Module, shrunk: nn.Module, config: Dict, device) -> Tuple[List, List]:
    layers = list(shrunk.features.children())

    identity_positions = as_list(config.identity_i)
    if identity_positions != sorted(identity_positions):
        raise ValueError(
            f"identity_i must be in ascending order, got {identity_positions}: each merge "
            "shifts the positions of every later one, so the correction below assumes it")

    padding = merged_padding(config.kernel_size)
    init_mode = _init_mode(config)

    merged_blocks = []
    probe_positions = set()     # positions in `layers` carrying a shrunk-side probe

    for merge_i, identity_i in enumerate(identity_positions):
        # each earlier merge shortened the Sequential
        idx = identity_i - merge_i * REMOVED_PER_MERGE
        _check_merge_site(layers, idx, identity_i)

        in_channels = layers[idx - 2].in_channels
        out_channels = layers[idx + 1].out_channels

        if config.is_depthseparableconv:
            merged_conv = DepthSeparableConv(
                in_channels, out_channels, config.kernel_size, padding).to(device)
        else:
            merged_conv = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=(config.kernel_size, config.kernel_size),
                padding=padding,
                stride=1,
                bias=True).to(device)

            if init_mode != 'none':
                _mean_init(merged_conv, layers, idx, device, init_mode, identity_i)

            merged_conv.weight.requires_grad = True
            merged_conv.bias.requires_grad = True

        layers[idx - 2:idx + 2] = [merged_conv]
        merged_blocks.append(MergedBlock(label=f'i{identity_i}', layer=merged_conv))

        if config.is_with_AMap_loss:
            # idx now points at the activation that follows the merged block
            layers[idx] = BlockWithAMap(layers[idx])
            probe_positions.add(idx)

    shrunk.features = nn.Sequential(*layers)

    amap_pairs = []
    if config.is_with_AMap_loss:
        reference_layers = list(reference.features.children())
        reference_positions = _reference_probe_positions(reference_layers, identity_positions)

        reference_probes = []
        for reference_i in reference_positions:
            probe = BlockWithAMap(reference_layers[reference_i])
            reference_layers[reference_i] = probe
            reference_probes.append(probe)

        reference.features = nn.Sequential(*reference_layers)
        freeze_model(reference)

        # a later merge can overwrite an earlier probe's position, so resolve
        # each position against the final Sequential rather than keeping the
        # objects created along the way
        shrunk_probes = [layers[i] for i in sorted(probe_positions)]
        amap_pairs = list(zip(reference_probes, shrunk_probes))

    return merged_blocks, amap_pairs
