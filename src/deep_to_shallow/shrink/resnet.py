"""Shrinking ResNet blocks.

Each (layer_nbr, block_nbr) pair names a residual block whose internal
activations have been linearized. The whole block is replaced by a single
trainable convolution wrapped in BlockWithRes, which keeps the block's residual
path and its trailing activation.

Two block shapes are supported, and which one is in front is read off the
Reference rather than declared in the config:

- **BasicBlock** (ResNet-18/34): ``conv1 -> relu1 -> conv2``. The merge target
  is ``conv1.in_channels -> conv2.out_channels`` and ``relu1`` is the activation
  that has to have been linearized.
- **Bottleneck** (ResNet-50, Table 2): ``conv1 -> relu -> conv2 -> relu ->
  conv3``. The merge target is ``conv1.in_channels -> conv3.out_channels``, and
  *both* internal activations have to have been linearized - a single
  replacement convolution spans both of them, so one surviving non-linearity
  makes the whole block unmergeable, not partially mergeable.

Everything the replacement needs beyond kernel_size is read off the Reference
block itself - whether a trailing ReLU survives, whether a closed-form solution
exists, how much padding keeps the spatial dimensions, how much the block
downsamples - rather than being restated in the config where it could
contradict the model.
"""
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from torch import nn

from deep_to_shallow.analytical import get_analytical_solution
from deep_to_shallow.modules import BlockWithAMap, BlockWithRes, DepthSeparableConv
from deep_to_shallow.shrink.base import (
    MergedBlock, as_list, block_stride, check_linearized, downsample_mode,
    is_live_activation, merged_padding,
)
from deep_to_shallow.utils import freeze_model


@dataclass(frozen=True)
class BlockPlan:
    """What one Reference block is replaced by, derived from the block itself.

    ``convs`` are the names of the convolutions the single replacement layer
    stands in for, in order; ``internal_activations`` the names of the
    activations between them, each of which must have been linearized;
    ``output_bn`` the BatchNorm ``is_with_bn2_in_student`` keeps (bn2 for a
    BasicBlock, bn3 for a Bottleneck - in both cases the block's *last* one);
    ``trailing_activation`` the one applied after the residual add.
    """

    kind: str
    convs: Tuple[str, ...]
    internal_activations: Tuple[str, ...]
    output_bn: str
    trailing_activation: Optional[str]


def _activation_name(block, position: int) -> Optional[str]:
    """The attribute holding the ``position``-th activation of a block.

    ``BasicBlock`` names them ``relu1``/``relu2``; ``Bottleneck`` applies one
    shared ``relu`` module at all three positions, so a Reference linearized by
    setting ``block.relu = nn.Identity()`` has linearized all of them at once -
    including the one after the residual add, which is why ``add_relu`` is
    derived from the same lookup instead of assumed.
    """
    numbered = f'relu{position}'
    if hasattr(block, numbered):
        return numbered
    return 'relu' if hasattr(block, 'relu') else None


def plan_block(block, layer_i, block_i) -> BlockPlan:
    """Decides how to replace one Reference block, or says why it cannot be.

    Raises with the block's name and position rather than letting a wrong merge
    target surface as a shape error at the residual add, far from the config
    line that caused it.
    """
    name = type(block).__name__
    where = f'layer{layer_i}[{block_i}]'

    if hasattr(block, 'conv3'):
        convs = ('conv1', 'conv2', 'conv3')
        kind, output_bn = 'Bottleneck', 'bn3'
    else:
        convs = ('conv1', 'conv2')
        kind, output_bn = 'BasicBlock', 'bn2'

    for attr in convs:
        if not hasattr(block, attr):
            raise ValueError(
                f"{where} is a {name} with no {attr!r}; this builder expects a residual "
                f"block exposing {'/'.join(convs)}")

    if not hasattr(block, output_bn):
        raise ValueError(
            f"{where} is a {name} with no {output_bn!r}; a {kind}-shaped block is "
            f"expected to end in {output_bn}, which is_with_bn2_in_student keeps")

    internal = []
    for position in range(1, len(convs)):
        activation_name = _activation_name(block, position)
        if activation_name is None:
            raise ValueError(
                f"{where} is a {name} with no activation at position {position} "
                f"(neither 'relu{position}' nor a shared 'relu'), so it cannot be verified "
                "that the activation between its convolutions was linearized")
        check_linearized(getattr(block, activation_name), f'{where}.{activation_name}')
        internal.append(activation_name)

    return BlockPlan(kind=kind, convs=convs, internal_activations=tuple(internal),
                     output_bn=output_bn,
                     trailing_activation=_activation_name(block, len(convs)))


def _warn_about_a_redundant_bias(merged_conv, label: str) -> None:
    """is_with_bn2_in_student makes the merged convolution's bias redundant.

    The kept BatchNorm is frozen and in eval mode, so it is a fixed affine
    rescale: ``gamma * (conv(x) + b - mu) / sigma + beta`` is the same function
    for every ``b``, absorbed into ``beta``. Those ``out_channels`` parameters
    are counted in the merged-layer totals Table 4's efficiency argument rests
    on, so it is worth saying so out loud rather than leaving it to be noticed.
    """
    bias = getattr(merged_conv, 'bias', None)
    if bias is None:
        # a DepthSeparableConv exposes no .bias; its pointwise stage carries one
        bias = getattr(getattr(merged_conv, 'pointwise', None), 'bias', None)
    if bias is None:
        return

    warnings.warn(
        f"{label}: is_with_bn2_in_student is True, so the merged layer's "
        f"{bias.numel()} bias parameters are redundant - the frozen eval-mode BatchNorm "
        "that follows absorbs any constant added before it. They are still trained and "
        "still counted in the merged-layer parameter total.",
        UserWarning, stacklevel=3)


def _warn_if_the_replacement_is_larger(merged_conv, block, plan: BlockPlan, label: str) -> None:
    """The replacement is meant to be cheaper than the block it stands in for.

    It is not automatically: a Bottleneck is cheap *because* it is narrow in the
    middle, and one dense kernel spanning ``conv1.in_channels ->
    conv3.out_channels`` is not. At layer3 of ResNet-50 the block holds ~1.1M
    parameters, a 1x1 replacement ~1.05M, and a 3x3 replacement ~9.4M - so the
    same config key that is the sensible default for a BasicBlock silently
    inflates the very number Table 4's efficiency argument reports.

    A warning rather than an error: a larger replacement is a legitimate
    accuracy-efficiency trade to make deliberately (Table 4 measures a 5x5 one),
    just not one to make by accident.
    """
    replaced = sum(getattr(block, name).weight.numel() for name in plan.convs)
    merged = sum(p.numel() for p in merged_conv.parameters())
    if merged <= replaced:
        return

    warnings.warn(
        f"{label}: the merged layer holds {merged:,} parameters against the "
        f"{replaced:,} of the {plan.kind} convolutions it replaces ({merged / replaced:.1f}x). "
        f"For a {plan.kind} spanning {getattr(block, plan.convs[0]).in_channels} -> "
        f"{getattr(block, plan.convs[-1]).out_channels} channels, kernel_size is what "
        "decides this - a narrower kernel (1 for a Bottleneck) keeps the merge on the "
        "cheaper side of the trade Table 4 reports.",
        UserWarning, stacklevel=3)


def build_resnet(reference: nn.Module, shrunk: nn.Module, config: Dict, device) -> Tuple[List, List]:
    layer_nbrs = as_list(config.layer_nbr)
    block_nbrs = as_list(config.block_nbr)
    if len(layer_nbrs) != len(block_nbrs):
        raise ValueError(
            f"layer_nbr and block_nbr must name the same number of blocks, got "
            f"{len(layer_nbrs)} and {len(block_nbrs)}")

    padding = merged_padding(config.kernel_size)
    fold_stride = downsample_mode(config) == 'stride'

    merged_blocks = []
    amap_pairs = []

    for layer_i, block_i in zip(layer_nbrs, block_nbrs):
        reference_block = getattr(reference, f'layer{layer_i}')[block_i]
        plan = plan_block(reference_block, layer_i, block_i)

        # the closed-form solution only exists when the second convolution has
        # zero padding (paper subsection 3.1), and only for a two-convolution
        # block; it is computed from the frozen Reference, so it has to be read
        # before the block is replaced
        analytical = None
        if plan.kind == 'BasicBlock' and tuple(reference_block.conv2.padding) == (0, 0):
            analytical = get_analytical_solution(
                reference, layer_i, block_i, device,
                is_with_second_batch=not config.is_with_bn2_in_student)

        # the merged block keeps whatever trailing activation the Reference has:
        # adding one it does not have, or dropping one it does, changes the
        # function being approximated. A Bottleneck whose shared 'relu' was
        # linearized has no trailing activation left, and the replacement
        # faithfully has none either.
        trailing = (getattr(reference_block, plan.trailing_activation)
                    if plan.trailing_activation else None)
        add_relu = is_live_activation(trailing)

        layer_to_replace = getattr(shrunk, f'layer{layer_i}')
        original_block = layer_to_replace[block_i]

        in_channels = getattr(original_block, plan.convs[0]).in_channels
        out_channels = getattr(original_block, plan.convs[-1]).out_channels
        # is_with_bn2_in_student keeps the Reference's last BatchNorm. It stays
        # frozen and in eval(), so it is a fixed affine rescale carrying running
        # statistics estimated for a *different* preceding convolution - a
        # starting point for the merged layer to work against, not a
        # normalisation of it.
        second_bn = (getattr(original_block, plan.output_bn)
                     if config.is_with_bn2_in_student else nn.Identity())
        downsample = getattr(original_block, 'downsample', None)

        # in 'pool' mode the replacement always runs at stride 1 and the spatial
        # reduction happens after it; in 'stride' mode it carries the block's
        # own total stride and no pooling is needed
        stride = block_stride(original_block, plan.convs) if fold_stride else 1

        if config.is_depthseparableconv:
            merged_conv = DepthSeparableConv(
                in_channels, out_channels, config.kernel_size, padding, stride=stride)
        else:
            merged_conv = nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=(config.kernel_size, config.kernel_size),
                padding=padding,
                stride=stride,
                bias=True)

        label = f'l{layer_i}-b{block_i}'
        if config.is_with_bn2_in_student:
            _warn_about_a_redundant_bias(merged_conv, label)
        _warn_if_the_replacement_is_larger(merged_conv, original_block, plan, label)

        # ReLU is already in BlockWithRes
        shrunk_block = BlockWithRes(
            conv=merged_conv,
            bn=second_bn,
            add_relu=add_relu,
            downsample=downsample,
            pool_to_residual=not fold_stride).to(device)

        merged_blocks.append(MergedBlock(
            label=label, layer=merged_conv, analytical=analytical))

        if config.is_with_AMap_loss:
            reference_layer = getattr(reference, f'layer{layer_i}')
            reference_probe = BlockWithAMap(reference_layer[block_i])
            reference_layer[block_i] = reference_probe

            shrunk_probe = BlockWithAMap(shrunk_block)
            shrunk_block = shrunk_probe
            amap_pairs.append((reference_probe, shrunk_probe))

        layer_to_replace[block_i] = shrunk_block

    # the Reference stays frozen; wrapping blocks in BlockWithAMap adds no
    # parameters, but re-freezing once here keeps that guarantee explicit
    freeze_model(reference)

    return merged_blocks, amap_pairs
