"""Shrinking MobileNetv2 InvertedResidual blocks.

When the activations inside an InvertedResidual block have been linearized, the
block collapses into a single Depthwise Separable convolution (paper subsection
4.1). config.identity_i gives (block index, conv index) pairs.

The stride of the replacement is the larger of the two it replaces, so the
output keeps the block's spatial behaviour, and the residual connection is
restored with BlockWithSkip when the original block had one.

An InvertedResidual's ``conv`` is one of:

  expand_ratio != 1   [ConvBNReLU(pw), ConvBNReLU(dw), Conv2d(pw-linear), BN]   len 4
  expand_ratio == 1   [ConvBNReLU(dw), Conv2d(pw-linear), BN]                   len 3
  already merged      [merged, BN, act, Conv2d(pw-linear), BN]                  len 5

``conv_idx`` names the first of the two entries being collapsed, so the
activation the merge crosses is the one ending that entry. Whatever the block
does on either side of that pair - the leading expansion, the projection, the
output BatchNorm - is kept.

Activation-map supervision (Eq. 3) is available here: the merge preserves each
block's output shape, so probes at block granularity pair up elementwise. It is
off in the shipped config because the replacement changes more of the block than
a ResNet merge does - one depthwise separable convolution stands in for
expand -> depthwise -> project - so ``am_loss_w`` wants tuning rather than
carrying over from the ResNet configs.
"""
from typing import Dict, List, Tuple

from torch import nn

from deep_to_shallow.modules import BlockWithAMap, BlockWithSkip, DepthSeparableConv
from deep_to_shallow.shrink.base import MergedBlock, check_linearized
from deep_to_shallow.utils import freeze_model

ALREADY_MERGED_LEN = 5   # this block has been through a previous merge
INVERTED_RESIDUAL_LEN = 4
NO_EXPANSION_LEN = 3     # expand_ratio == 1: no leading pointwise expansion


def _unwrap(block) -> Tuple[bool, List]:
    """Returns (has residual connection, the block's inner layers)."""
    if isinstance(block, BlockWithSkip):
        return True, list(block.block.children())
    if isinstance(block, nn.Sequential):
        return False, list(block.children())
    return block.use_res_connect, list(block.conv.children())


def _crossed_activation(inner: List, conv_idx: int):
    """The activation sitting between the two entries being collapsed.

    Returns None when the layout is not one this builder recognises - the
    caller turns that into an error rather than merging blindly.
    """
    if len(inner) == ALREADY_MERGED_LEN:
        return inner[2]                      # [merged, BN, act, conv, BN]

    if not 0 <= conv_idx < len(inner) - 1:
        return None

    leading = inner[conv_idx]
    # a ConvBNReLU is a Sequential ending in its activation
    if isinstance(leading, nn.Sequential) and len(leading) >= 3:
        return leading[-1]
    return None


def _check_block(block_idx: int, conv_idx: int, inner: List) -> None:
    """Refuses to collapse a block whose activation is still a non-linearity.

    This is the precondition the whole method rests on (paper subsection 3.2).
    Without it the replacement is fitted to a block that still contains its
    ReLU6s, which trains and reports metrics while approximating nothing the
    method's argument covers.
    """
    if len(inner) not in (NO_EXPANSION_LEN, INVERTED_RESIDUAL_LEN, ALREADY_MERGED_LEN):
        raise ValueError(
            f"features[{block_idx}] unwraps to {len(inner)} inner layers; this builder "
            f"handles an InvertedResidual ({INVERTED_RESIDUAL_LEN} layers, or "
            f"{NO_EXPANSION_LEN} when expand_ratio is 1) or an already-merged block "
            f"({ALREADY_MERGED_LEN})")

    activation = _crossed_activation(inner, conv_idx)
    if activation is None:
        raise ValueError(
            f"conv_idx {conv_idx} does not name a mergeable position in features[{block_idx}], "
            f"whose inner layers are {[type(m).__name__ for m in inner]}")

    check_linearized(activation, f'features[{block_idx}] conv[{conv_idx}] activation')


def _merged_shape(inner: List, conv_idx: int) -> Tuple[int, int, int]:
    """(in_channels, out_channels, stride) for the replacement convolution."""
    if len(inner) == ALREADY_MERGED_LEN:
        return (inner[0].in_channels,
                inner[-2].out_channels,
                max(inner[0].stride[0], inner[-2].stride[0]))
    if len(inner) == INVERTED_RESIDUAL_LEN and conv_idx == 0:
        return (inner[0][0].in_channels,
                inner[1][0].out_channels,
                max(inner[0][0].stride[0], inner[1][0].stride[0]))
    return (inner[conv_idx][0].in_channels,
            inner[conv_idx + 1].out_channels,
            max(inner[conv_idx][0].stride[0], inner[conv_idx + 1].stride[0]))


def _replacement_block(inner: List, conv_idx: int, merged_conv: nn.Module) -> nn.Module:
    """The merged convolution plus whatever the block keeps on either side of it.

    The merge collapses two entries; everything else the block did still has to
    happen. In particular the block's **output BatchNorm** - the last entry in
    every layout - is not part of what is being merged, and two of these
    branches used to drop it.

    On a *trained* Reference that BatchNorm is a real per-channel affine map:
    with representative statistics it moves unit-variance input to std 1.11 and
    shifts its mean, an L1 of 0.45. Dropping it leaves the block's output
    *shape* untouched, which is why it went unnoticed - and with the
    activation-alignment term of Eq. 3 switched on it would have shown up as a
    constant offset between the two maps, which the merged layer would spend its
    capacity chasing instead of matching the block.

    (On an untrained model the effect is invisible: a freshly built BatchNorm
    has weight 1, bias 0, running mean 0 and variance 1, so in eval mode it is
    the identity. The tests therefore check that the Reference's BatchNorm is
    still *there and unchanged*, not that some output statistic moved.)
    """
    if len(inner) == ALREADY_MERGED_LEN:
        # [merged, BN, act, conv(pw-linear), BN] - the first four collapse again
        return nn.Sequential(merged_conv, inner[-1])

    if len(inner) == NO_EXPANSION_LEN:
        # [ConvBNReLU(dw), conv(pw-linear), BN] - both convolutions collapse
        return nn.Sequential(merged_conv, inner[-1])

    if conv_idx == 0:
        # [pw, dw, conv, BN] - the expansion and depthwise collapse; the
        # depthwise's BN and activation, and the projection, are kept
        return nn.Sequential(merged_conv, inner[1][1], inner[1][2], inner[2], inner[3])

    # [pw, dw, conv, BN] - the depthwise and projection collapse; the leading
    # expansion and the output BN are kept
    return nn.Sequential(inner[0], merged_conv, inner[3])


def _block_conv_pairs(identity_i) -> List[Tuple[int, int]]:
    """Reads ``identity_i`` as (block index, conv index) pairs.

    VGG's ``identity_i`` is a flat list of ints, so writing the flat form here
    is the obvious mistake - and it used to surface as a bare
    ``TypeError: cannot unpack non-iterable int object`` from inside the merge
    loop, naming neither the key nor the architecture.
    """
    if identity_i is None:
        raise ValueError("MobileNetv2 needs identity_i: a list of [block, conv] pairs")

    pairs = []
    for entry in identity_i:
        try:
            block_idx, conv_idx = entry
        except (TypeError, ValueError):
            raise ValueError(
                f"identity_i entry {entry!r} is not a [block, conv] pair. For MobileNetv2 "
                "identity_i names positions inside features as pairs, e.g. [[4, 0]] - "
                "unlike VGG, where it is a flat list of positions.") from None
        pairs.append((int(block_idx), int(conv_idx)))

    return pairs


def build_mobilenet(reference: nn.Module, shrunk: nn.Module, config: Dict, device) -> Tuple[List, List]:
    with_amaps = getattr(config, 'is_with_AMap_loss', False)

    reference_layers = list(reference.features.children())
    layers = list(shrunk.features.children())
    merged_blocks = []
    amap_pairs = []

    for block_idx, conv_idx in _block_conv_pairs(config.identity_i):
        # the precondition is a fact about the Reference, so check it there
        _, reference_inner = _unwrap(reference_layers[block_idx])
        _check_block(block_idx, conv_idx, reference_inner)

        use_res_connect, inner = _unwrap(layers[block_idx])
        in_channels, out_channels, stride = _merged_shape(inner, conv_idx)

        merged_conv = DepthSeparableConv(
            in_channels=in_channels, out_channels=out_channels,
            kernel_size=3, padding=1, stride=stride)

        replacement = _replacement_block(inner, conv_idx, merged_conv)

        if use_res_connect:
            replacement = BlockWithSkip(replacement)

        replacement = replacement.to(device)
        merged_blocks.append(MergedBlock(label=f'b{block_idx}-c{conv_idx}', layer=merged_conv))

        if with_amaps:
            # probe at block granularity, as the ResNet builder does: the merge
            # preserves the block's output shape at every site, so the Reference
            # and Shrunk maps line up elementwise with nothing to reconcile
            reference_probe = BlockWithAMap(reference_layers[block_idx])
            reference_layers[block_idx] = reference_probe

            shrunk_probe = BlockWithAMap(replacement)
            replacement = shrunk_probe
            amap_pairs.append((reference_probe, shrunk_probe))

        layers[block_idx] = replacement

    shrunk.features = nn.Sequential(*layers)

    if with_amaps:
        reference.features = nn.Sequential(*reference_layers)
        freeze_model(reference)

    return merged_blocks, amap_pairs
