"""Analytical layer merging (paper subsection 3.1) - the baseline our method is
compared against in Table 1.

Composing two convolutions in closed form is only valid when the second
convolution uses zero padding, and it yields an equivalent kernel of size
kA + kC - 1, i.e. a larger kernel than either input. Both limitations are the
motivation for the loss-based merging implemented in the rest of the package.

BatchNorm is folded into the preceding convolution first (fuse_conv_and_bn),
as assumed in the paper's Preliminaries.
"""
from typing import Tuple

import torch
from torch import nn

from deep_to_shallow.linearization import check_linearized

# submodules a two-convolution residual block is allowed to contain; anything
# else sits in the conv1 -> conv2 path (or alters it) and would be silently
# dropped by the closed-form composition below.
_EXPECTED_SUBMODULES = {'conv1', 'bn1', 'relu1', 'conv2', 'bn2', 'relu2', 'relu', 'downsample'}


def _mergeable_pair(block) -> Tuple[Tuple, Tuple]:
    """Returns ((conv1, bn1), (conv2, bn2)) for an analytically mergeable block.

    Raises with a specific reason when the block is not one, rather than
    returning something that merges into meaningless weights.
    """
    name = type(block).__name__

    if hasattr(block, 'conv3') or hasattr(block, 'bn3'):
        raise ValueError(
            f"analytical merging supports two-convolution blocks only, but {name} has a "
            "third convolution. This is a limit of the Table 1 baseline, not of the "
            "method: shrink/resnet.py merges a three-convolution Bottleneck with the "
            "loss-based path (Table 2's ResNet-50 row)")

    for attr in ('conv1', 'bn1', 'conv2', 'bn2'):
        if not hasattr(block, attr):
            raise ValueError(
                f"{name} has no '{attr}'; analytical merging expects a block exposing "
                "conv1/bn1/conv2/bn2")

    if not hasattr(block, 'relu1'):
        raise ValueError(
            f"{name} has no 'relu1', so it cannot be verified that the activation between "
            "conv1 and conv2 was linearized")

    # the same predicate the loss-based merge uses, deliberately: this used to
    # require exactly nn.Identity, so a Reference linearized by a method that
    # leaves its own module behind passed shrink's check and then failed here -
    # with a message asserting the opposite of what that check established
    check_linearized(block.relu1, f'{name}.relu1')

    unexpected = [n for n, _ in block.named_children() if n not in _EXPECTED_SUBMODULES]
    if unexpected:
        raise ValueError(
            f"{name} contains {unexpected}, which analytical merging would silently ignore "
            f"(e.g. {name}.forward may apply pooling between the convolutions)")

    return (block.conv1, block.bn1), (block.conv2, block.bn2)


def _square(value, name: str, where: str) -> int:
    """A conv attribute that must be the same in both spatial dimensions."""
    first, second = value
    if first != second:
        raise ValueError(
            f"{where} has {name} {tuple(value)}; the closed-form composition is derived "
            "for square kernels and equal spatial parameters")
    return int(first)


def _dilate(weight: torch.Tensor, spacing: int) -> torch.Tensor:
    """Spreads a kernel's taps ``spacing`` apart, filling the gaps with zeros.

    A convolution with dilation d is the same operation as an undilated one
    whose kernel has d-1 zeros between every pair of taps. Writing the
    composition in terms of undilated kernels is what lets both inputs' strides
    and dilations be folded into a single equivalent kernel below.
    """
    if spacing == 1:
        return weight

    out_c, in_c, k_h, k_w = weight.shape
    spread = weight.new_zeros(out_c, in_c, (k_h - 1) * spacing + 1, (k_w - 1) * spacing + 1)
    spread[:, :, ::spacing, ::spacing] = weight
    return spread


@torch.no_grad()
def calculate_equivalent_convolutional_layer(conv1, conv2, device):
    """Closed-form composition of two convolutions (valid for zero padding in conv2).

    Writing conv1 with stride s1 and dilation d1, and conv2 with stride s2,
    dilation d2 and no padding, one output element is

        z[n] = sum_k w2[k] y[n*s2 + k*d2]
             = sum_k sum_m w2[k] w1[m] x[n*s2*s1 + k*d2*s1 + m*d1]

    so the composition is a single convolution of **stride s1*s2** whose kernel
    is supported on the offsets ``k*d2*s1 + m*d1``. That is exactly the full
    convolution of w1 spread by d1 with w2 spread by d2*s1 - note conv1's
    *stride* enters as a spacing on conv2's kernel, which is why a strided
    conv1 was silently producing a wrong-sized output before.

    Padding stays conv1's: conv2 contributes none, by assumption.

    The composed bias has two parts. conv1's bias leaves a constant field on
    every channel, which conv2's *weights* then mix - computed with
    ``bias=None`` so conv2's own bias is not folded in twice. conv2's bias
    passes straight through and is added once.
    """
    for conv, where in ((conv1, 'conv1'), (conv2, 'conv2')):
        if conv.groups != 1:
            raise ValueError(
                f"{where} has groups={conv.groups}; a composition of grouped convolutions "
                "is not a single dense convolution, so no closed form exists here")
        _square(conv.kernel_size, 'kernel_size', where)
        _square(conv.stride, 'stride', where)
        _square(conv.dilation, 'dilation', where)
        _square(conv.padding, 'padding', where)

    if tuple(conv2.padding) != (0, 0):
        raise ValueError(
            f"conv2 has padding {tuple(conv2.padding)}; the closed form of subsection 3.1 "
            "holds only when the second convolution is unpadded")

    stride1, stride2 = conv1.stride[0], conv2.stride[0]
    dilation1, dilation2 = conv1.dilation[0], conv2.dilation[0]

    weight1 = _dilate(conv1.weight.detach().to(device), dilation1)
    # conv1's stride spaces out the positions conv2 reaches, so it multiplies
    # conv2's own dilation
    weight2 = _dilate(conv2.weight.detach().to(device), dilation2 * stride1)

    # full convolution of the two kernels: (in, out1, .) * (out2, out1, .)
    weight_eq = torch.conv2d(
        weight1.permute(1, 0, 2, 3),
        weight2.flip(-1, -2),
        padding=[weight2.shape[-2] - 1, weight2.shape[-1] - 1],
    ).permute(1, 0, 2, 3)

    conv_eq = nn.Conv2d(in_channels=conv1.in_channels,
                        out_channels=conv2.out_channels,
                        kernel_size=(weight_eq.shape[-2], weight_eq.shape[-1]),
                        stride=stride1 * stride2,
                        padding=conv1.padding[0],
                        ).to(device)

    if conv1.bias is None:
        conv1_bias = torch.zeros(conv1.out_channels, device=device)
    else:
        conv1_bias = conv1.bias.detach().to(device)

    if conv2.bias is None:
        conv2_bias = torch.zeros(conv2.out_channels, device=device)
    else:
        conv2_bias = conv2.bias.detach().to(device)

    # conv2's response to the constant field conv1's bias leaves behind: the
    # sum of conv2's weights over its spatial extent, per output channel
    bias_from_conv1 = (conv2.weight.detach().to(device).sum(dim=(2, 3)) @ conv1_bias)
    bias_eq = bias_from_conv1 + conv2_bias

    conv_eq.weight = nn.Parameter(weight_eq)
    conv_eq.bias = nn.Parameter(bias_eq)

    return conv_eq


# function from https://nenadmarkus.com/p/fusing-batchnorm-and-conv/
@torch.no_grad()
def fuse_conv_and_bn(conv, bn, device):
    """Folds a BatchNorm layer into the weights and bias of the preceding conv.

    BatchNorm scales each output channel, so folding it is a per-output-channel
    rescale of the kernel - which is independent of stride, padding, dilation
    and grouping. All four are carried across unchanged; they used to be
    dropped, which made a dilated convolution silently fuse into one with a
    different receptive field, and a grouped one fail on a reshape.
    """
    fusedconv = torch.nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True
    ).to(device)

    # prepare filters
    w_conv = conv.weight.clone().view(conv.out_channels, -1).to(device)
    w_bn = torch.diag(bn.weight.div(torch.sqrt(bn.eps + bn.running_var))).to(device)
    fusedconv.weight = nn.Parameter(torch.mm(w_bn, w_conv).view(fusedconv.weight.size()))

    # prepare spatial bias
    if conv.bias is not None:
        b_conv = conv.bias
    else:
        b_conv = torch.zeros(conv.weight.size(0)).to(device)
    b_bn = bn.bias - bn.weight.mul(bn.running_mean).div(torch.sqrt(bn.running_var + bn.eps))
    fusedconv.bias = nn.Parameter(torch.matmul(w_bn, b_conv) + b_bn)

    return fusedconv


def get_analytical_conv(model, layer_nbr, block_nbr, device, is_with_second_batch=False):
    """Analytically merged convolution for one block of the Reference model.

    Only valid when the second convolution uses zero padding; used for the
    Table 1 comparison against loss-based merging.
    """
    block = getattr(model, f'layer{layer_nbr}')[block_nbr]
    (conv1, bn1), (conv2, bn2) = _mergeable_pair(block)

    first = fuse_conv_and_bn(conv1, bn1, device)
    second = fuse_conv_and_bn(conv2, bn2, device) if is_with_second_batch else conv2

    return calculate_equivalent_convolutional_layer(first, second, device=device)


def get_analytical_solution(model, layer_nbr, block_nbr, device, is_with_second_batch=False):
    """The analytically merged convolution as weights, bias and stride.

    Detached: this is a fixed reference point to measure the learned layer
    against, never something to backpropagate through. The stride comes with it
    because a kernel distance only means anything between operators that stride
    the same way.
    """
    from deep_to_shallow.shrink.base import AnalyticalSolution   # avoids a cycle at import time

    conv = get_analytical_conv(model, layer_nbr, block_nbr, device, is_with_second_batch)
    return AnalyticalSolution(weight=conv.weight.detach(),
                              bias=conv.bias.detach(),
                              stride=conv.stride[0])


def align_to_analytical(learned: torch.Tensor, analytical: torch.Tensor):
    """Puts a learned kernel on the same footing as the analytical solution.

    Analytical merging produces a kernel of size kA + kC - 1, so it is larger
    than a deliberately compact replacement (Table 1 compares a learned 3x3
    against an analytical 5x5). A kxk kernel is exactly a KxK kernel whose outer
    ring is zero, so centre-embedding the smaller one makes the two directly
    comparable. Returns None when they can't be reconciled.
    """
    if learned.shape == analytical.shape:
        return learned
    if learned.dim() != 4 or learned.shape[:2] != analytical.shape[:2]:
        return None

    learned_k, analytical_k = learned.shape[-1], analytical.shape[-1]
    if learned_k > analytical_k or (analytical_k - learned_k) % 2 != 0:
        return None

    border = (analytical_k - learned_k) // 2
    return nn.functional.pad(learned, (border,) * 4)


# Elementwise distances between two *kernels*. Deliberately not the Eq. 3
# distances of losses.py: those carry batch semantics (a norm per sample,
# averaged over the batch) and a kernel has no batch dimension.
KERNEL_DISTANCES = {
    'L1': nn.L1Loss(reduction='mean'),
    'L2': nn.MSELoss(reduction='mean'),
}


def analytical_distances(merged_blocks, distance: str = 'L1') -> Tuple[dict, list]:
    """How far each learned merged layer is from its closed-form solution.

    Returns ``(distances, skipped)``: a dict of numbers, and a list of
    ``(label, reason)`` pairs for the blocks no number is defined for. The
    reasons used to be written into the dict itself, as strings under
    ``analytical-skipped-<label>`` keys - and that dict goes straight to
    ``logger.log()``, so a diagnostic string landed in the same namespace as
    the numeric distances it was explaining. Two return values instead.

    A distance is only defined where a closed form exists *and* the two are the
    same kind of operator. A strided analytical convolution against a stride-1
    learned one is skipped: with ``downsample_mode: 'pool'`` the learned layer
    runs at stride 1 inside BlockWithRes and the spatial reduction happens
    afterwards, so the kernels are not comparable, and reporting a number for
    them would look exactly like the meaningful case.
    """
    try:
        distance_fn = KERNEL_DISTANCES[distance]
    except KeyError:
        raise NotImplementedError(
            f"unknown kernel distance {distance!r}; expected one of "
            f"{sorted(KERNEL_DISTANCES)}") from None

    distances = {}
    skipped = []

    for block in merged_blocks:
        solution = block.analytical
        if solution is None:
            continue
        if not hasattr(block.layer, 'weight'):
            # e.g. a depthwise separable replacement: two kernels, not one
            skipped.append((block.label, 'the replacement layer has no single kernel'))
            continue

        learned_stride = getattr(block.layer, 'stride', (1, 1))[0]
        if solution.stride != learned_stride:
            skipped.append((block.label,
                            f'stride {solution.stride} vs {learned_stride}'))
            continue

        learned_w = align_to_analytical(block.layer.weight.detach().cpu(),
                                        solution.weight.cpu())
        if learned_w is None:
            skipped.append((block.label,
                            f'kernel {tuple(block.layer.weight.shape)} cannot be centred '
                            f'in the analytical {tuple(solution.weight.shape)}'))
            continue

        distances[f'mean-{distance}-analytical-ws-{block.label}'] = distance_fn(
            learned_w, solution.weight.cpu())
        distances[f'mean-{distance}-analytical-bias-{block.label}'] = distance_fn(
            block.layer.bias.detach().cpu(), solution.bias.cpu())

    return distances, skipped
